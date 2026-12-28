import time
import weakref
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from threading import Event, RLock, current_thread, main_thread
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from napari._tests.utils import DEFAULT_TIMEOUT_SECS, LockableData
from napari.components import Dims, _layer_slicer as slicer_module
from napari.components._layer_slicer import _LayerSlicer
from napari.layers import Image, Labels, Points
from napari.utils._dask_utils import _DaskAdmission
from napari.utils.notifications import notification_manager

# The following fakes are used to control execution of slicing across
# multiple threads, while also allowing us to mimic real classes
# (like layers) in the code base. This allows us to assert state and
# conditions that may only be temporarily true at different stages of
# an asynchronous task.


@dataclass(frozen=True)
class FakeSliceResponse:
    id: int


@dataclass(frozen=True)
class FakeSliceRequest:
    id: int
    lock: RLock

    def __call__(self) -> FakeSliceResponse:
        assert current_thread() != main_thread()
        with self.lock:
            return FakeSliceResponse(id=self.id)


class FakeAsyncLayer:
    def __init__(self, on_unloaded: Callable[[], None] | None = None) -> None:
        self.on_unloaded = on_unloaded
        self._last_slice_id: int = 0
        self._slice_request_count: int = 0
        self.slice_count: int = 0
        self.loaded: bool = True
        self.visible: bool = True
        self.lock: RLock = RLock()

    def _make_slice_request(self, dims: Dims) -> FakeSliceRequest:
        assert current_thread() == main_thread()
        self._slice_request_count += 1
        return FakeSliceRequest(id=self._slice_request_count, lock=self.lock)

    def _update_slice_response(self, response: FakeSliceResponse):
        self.slice_count = response.id

    def _slice_dims(self, *args, **kwargs) -> None:
        self.slice_count += 1

    def _set_unloaded_slice_id(self, slice_id: int) -> None:
        self._last_slice_id = slice_id
        if self.loaded:
            self.loaded = False
            if self.on_unloaded is not None:
                self.on_unloaded()

    def _update_loaded_slice_id(self, slice_id: int) -> None:
        if self._last_slice_id == slice_id:
            self.loaded = True

    @property
    def _slicing_state(self):
        return self


class FakeSyncLayer:
    def __init__(self) -> None:
        self.slice_count: int = 0
        self.visible: bool = True

    def _slice_dims(self, *args, **kwargs) -> None:
        self.slice_count += 1

    @property
    def _slicing_state(self):
        return self


@pytest.fixture
def layer_slicer(monkeypatch):
    monkeypatch.setattr(
        slicer_module, 'resolve_async_slicing_workers', lambda _: 1
    )
    layer_slicer = _LayerSlicer()
    layer_slicer._force_sync = False
    yield layer_slicer
    layer_slicer.shutdown()


def test_submit_with_one_async_layer_no_block(layer_slicer):
    layer = FakeAsyncLayer()

    [future] = layer_slicer.submit(layers=[layer], dims=Dims())

    assert _wait_for_response(future)[layer].id == 1


def test_worker_setting_applies_to_new_slicers(monkeypatch):
    settings = SimpleNamespace(
        experimental=SimpleNamespace(async_=True, async_slicing_workers=0)
    )
    monkeypatch.setattr(slicer_module, 'get_settings', lambda: settings)
    monkeypatch.setattr(
        'napari.settings._experimental._usable_logical_cpus', lambda: 24
    )
    auto = _LayerSlicer()
    settings.experimental.async_slicing_workers = 1
    explicit = _LayerSlicer()
    try:
        assert auto._max_reads == 8
        assert explicit._max_reads == 1
    finally:
        auto.shutdown()
        explicit.shutdown()


def test_submit_with_multiple_async_layer_no_block(layer_slicer):
    layer1 = FakeAsyncLayer()
    layer2 = FakeAsyncLayer()

    future1, future2 = layer_slicer.submit(
        layers=[layer1, layer2], dims=Dims()
    )

    assert list(_wait_for_response(future1)) == [layer1]
    assert list(_wait_for_response(future2)) == [layer2]
    assert _wait_for_response(future1)[layer1].id == 1
    assert _wait_for_response(future2)[layer2].id == 1


def test_completed_future_releases_request(layer_slicer, monkeypatch):
    layer = FakeAsyncLayer()
    requests = []
    make_request = layer._make_slice_request

    def track_request(dims):
        request = make_request(dims)
        requests.append(weakref.ref(request))
        return request

    monkeypatch.setattr(layer, '_make_slice_request', track_request)
    [future] = layer_slicer.submit(layers=[layer], dims=Dims())
    assert _wait_for_response(future)[layer].id == 1
    layer_slicer.shutdown()

    assert requests[0]() is None


@pytest.mark.parametrize('position', [0, 1, 2])
def test_nested_submission_keeps_unaffected_layers(layer_slicer, position):
    """The nested request can replace an earlier or later sibling."""
    dims = Dims()
    nested = []

    def resubmit():
        assert layer_slicer.is_submitting
        nested.append(layer_slicer.submit(layers=[a, c], dims=dims))

    a = FakeAsyncLayer(on_unloaded=resubmit)
    b, c = FakeAsyncLayer(), FakeAsyncLayer()
    sync = FakeSyncLayer()
    hidden = FakeAsyncLayer()
    hidden.visible = False
    layers = [b, c, sync, hidden]
    layers.insert(position, a)
    outer = layer_slicer.submit(layers=layers, dims=dims)

    [remaining] = [future for future in outer if not future.cancelled()]
    assert _wait_for_response(remaining) == {b: FakeSliceResponse(1)}
    latest_a, latest_c = nested[0]
    assert _wait_for_response(latest_a) == {a: FakeSliceResponse(2)}
    assert _wait_for_response(latest_c) == {c: FakeSliceResponse(2)}
    assert c._last_slice_id == 2
    assert layer_slicer.submission_count == 2
    assert sync.slice_count == hidden.slice_count == 1
    assert not layer_slicer.is_submitting


def test_nested_submissions_replace_only_overlapping_layers(layer_slicer):
    dims = Dims()
    tasks = []

    def resubmit_a_and_b():
        tasks.append(layer_slicer.submit(layers=[a, b], dims=dims))

    def resubmit_a():
        tasks.append(layer_slicer.submit(layers=[a], dims=dims))

    a = FakeAsyncLayer(on_unloaded=resubmit_a_and_b)
    b = FakeAsyncLayer(on_unloaded=resubmit_a)
    c = FakeAsyncLayer()
    outer = layer_slicer.submit(layers=[a, b, c], dims=dims)

    [latest] = tasks[0]
    superseded, other = tasks[1]
    assert superseded.cancelled()
    assert _wait_for_response(latest) == {a: FakeSliceResponse(3)}
    assert _wait_for_response(other) == {b: FakeSliceResponse(2)}
    assert outer[0].cancelled()
    assert outer[1].cancelled()
    assert _wait_for_response(outer[2]) == {c: FakeSliceResponse(1)}
    assert not layer_slicer.is_submitting


def test_nested_submission_replaces_pending_batch(layer_slicer):
    dims = Dims()
    nested = []

    def resubmit():
        nested.append(layer_slicer.submit(layers=[a], dims=dims))

    a = FakeAsyncLayer(on_unloaded=resubmit)
    blocker = FakeAsyncLayer()
    with blocker.lock:
        [running] = layer_slicer.submit(layers=[blocker], dims=dims)
        _wait_until_running(running)
        [outer] = layer_slicer.submit(layers=[a], dims=dims)
        assert outer.cancelled()
        [latest] = layer_slicer.submit(layers=[a], dims=dims)
        assert nested[0][0].cancelled()

    assert _wait_for_response(latest) == {a: FakeSliceResponse(3)}


def test_wait_until_idle_tracks_superseded_running_task(layer_slicer):
    layer = FakeAsyncLayer()
    dims = Dims()

    with layer.lock:
        [running] = layer_slicer.submit(layers=[layer], dims=dims)
        _wait_until_running(running)
        [replacement] = layer_slicer.submit(layers=[layer], dims=dims)
        assert replacement.cancel()

        with pytest.raises(TimeoutError, match='Slicing 1 tasks'):
            layer_slicer.wait_until_idle(timeout=0)

    layer_slicer.wait_until_idle(timeout=DEFAULT_TIMEOUT_SECS)


def test_submit_emits_ready_event_when_done(layer_slicer):
    layer = FakeAsyncLayer()
    event_result = None

    def on_done(event):
        nonlocal event_result
        event_result = event.value

    layer_slicer.events.ready.connect(on_done)

    [future] = layer_slicer.submit(layers=[layer], dims=Dims())
    actual_result = _wait_for_result(future)

    assert actual_result is event_result


def test_submit_with_one_sync_layer(layer_slicer):
    layer = FakeSyncLayer()
    assert layer.slice_count == 0

    futures = layer_slicer.submit(layers=[layer], dims=Dims())

    assert layer.slice_count == 1
    assert futures == []


def test_submit_with_multiple_sync_layer(layer_slicer):
    layer1 = FakeSyncLayer()
    layer2 = FakeSyncLayer()
    assert layer1.slice_count == 0
    assert layer2.slice_count == 0

    futures = layer_slicer.submit(layers=[layer1, layer2], dims=Dims())

    assert layer1.slice_count == 1
    assert layer2.slice_count == 1
    assert futures == []


def test_submit_with_mixed_layers(layer_slicer):
    layer1 = FakeAsyncLayer()
    layer2 = FakeSyncLayer()
    assert layer1.slice_count == 0
    assert layer2.slice_count == 0

    [future] = layer_slicer.submit(layers=[layer1, layer2], dims=Dims())

    assert layer2.slice_count == 1
    assert _wait_for_response(future)[layer1].id == 1
    assert layer2 not in _wait_for_response(future)


def test_submit_lock_blocking(layer_slicer):
    dims = Dims()
    layer = FakeAsyncLayer()

    assert layer.slice_count == 0
    with layer.lock:
        [blocked] = layer_slicer.submit(layers=[layer], dims=dims)
        assert not blocked.done()

    assert _wait_for_response(blocked)[layer].id == 1


def test_submit_multiple_calls_cancels_pending(layer_slicer):
    dims = Dims()
    layer = FakeAsyncLayer()

    with layer.lock:
        [blocked] = layer_slicer.submit(layers=[layer], dims=dims)
        _wait_until_running(blocked)
        [pending] = layer_slicer.submit(layers=[layer], dims=dims)
        assert not pending.running()
        layer_slicer.submit(layers=[layer], dims=dims)
        assert not blocked.done()

    done, _ = wait([pending], timeout=DEFAULT_TIMEOUT_SECS)
    assert pending in done
    assert pending.cancelled()


def test_submit_cancels_pending_tasks_of_each_layer(layer_slicer):
    dims = Dims()
    blocker = FakeAsyncLayer()
    layer1 = FakeAsyncLayer()
    layer2 = FakeAsyncLayer()

    with blocker.lock:
        [blocked] = layer_slicer.submit(layers=[blocker], dims=dims)
        _wait_until_running(blocked)
        [pending1] = layer_slicer.submit(layers=[layer1], dims=dims)
        [pending2] = layer_slicer.submit(layers=[layer2], dims=dims)
        layer_slicer.submit(layers=[layer1, layer2], dims=dims)

    assert pending1.cancelled()
    assert pending2.cancelled()


def test_submit_one_layer_cancels_only_its_pending_task(layer_slicer):
    dims = Dims()
    blocker = FakeAsyncLayer()
    layer1 = FakeAsyncLayer()
    layer2 = FakeAsyncLayer()

    with blocker.lock:
        [blocked] = layer_slicer.submit(layers=[blocker], dims=dims)
        _wait_until_running(blocked)
        pending1, pending2 = layer_slicer.submit(
            layers=[layer1, layer2], dims=dims
        )
        layer_slicer.submit(layers=[layer1], dims=dims)

    assert pending1.cancelled()
    assert _wait_for_response(pending2)[layer2].id == 1


def test_submit_mixed_allows_sync_to_run(layer_slicer):
    """ensure that a blocked async slice doesn't block sync slicing"""
    dims = Dims()
    layer1 = FakeAsyncLayer()
    layer2 = FakeSyncLayer()
    with layer1.lock:
        [blocked] = layer_slicer.submit(layers=[layer1], dims=dims)
        layer_slicer.submit(layers=[layer2], dims=dims)
        assert layer2.slice_count == 1
        assert not blocked.done()

    assert _wait_for_response(blocked)[layer1].id == 1


def test_submit_mixed_allows_sync_to_run_one_slicer_call(layer_slicer):
    """ensure that a blocked async slice doesn't block sync slicing"""
    dims = Dims()
    layer1 = FakeAsyncLayer()
    layer2 = FakeSyncLayer()
    with layer1.lock:
        [blocked] = layer_slicer.submit(layers=[layer1, layer2], dims=dims)

        assert layer2.slice_count == 1
        assert not blocked.done()

    assert _wait_for_response(blocked)[layer1].id == 1


def test_submit_with_multiple_async_layer_with_all_locked(
    layer_slicer,
):
    """ensure that if only all layers are locked, none continue"""
    dims = Dims()
    layer1 = FakeAsyncLayer()
    layer2 = FakeAsyncLayer()

    with layer1.lock, layer2.lock:
        blocked1, blocked2 = layer_slicer.submit(
            layers=[layer1, layer2], dims=dims
        )
        assert not blocked1.done()
        assert not blocked2.done()

    assert _wait_for_response(blocked1)[layer1].id == 1
    assert _wait_for_response(blocked2)[layer2].id == 1


def test_submit_task_to_layers_lock(layer_slicer):
    """ensure that if only one layer has a lock, the non-locked layer
    can continue"""
    dims = Dims()
    layer = FakeAsyncLayer()

    with layer.lock:
        [task] = layer_slicer.submit(layers=[layer], dims=dims)
        _wait_until_running(task)
        assert not task.done()

    assert _wait_for_response(task)[layer].id == 1
    layer_slicer.wait_until_idle(timeout=DEFAULT_TIMEOUT_SECS)
    assert not layer_slicer._active


def test_submit_exception_main_thread(layer_slicer):
    """Exception is raised on the main thread from an error on the main
    thread immediately when the task is created."""

    class FakeAsyncLayerError(FakeAsyncLayer):
        def _make_slice_request(self, dims) -> FakeSliceRequest:
            raise RuntimeError('_make_slice_request')

    layer = FakeAsyncLayerError()
    with pytest.raises(RuntimeError, match='_make_slice_request'):
        layer_slicer.submit(layers=[layer], dims=Dims())
    assert not layer_slicer.is_submitting


def test_submit_exception_subthread_on_result(layer_slicer, monkeypatch):
    """Exception is raised on the main thread from an error on a subthread
    only after result is called, not upon submission of the task."""
    errors = []

    def _record_error(exctype, value, traceback, thread=None):
        errors.append((exctype, value))

    monkeypatch.setattr(notification_manager, 'receive_error', _record_error)

    @dataclass(frozen=True)
    class FakeSliceRequestError(FakeSliceRequest):
        def __call__(self) -> FakeSliceResponse:
            assert current_thread() != main_thread()
            raise RuntimeError('FakeSliceRequestError')

    class FakeAsyncLayerError(FakeAsyncLayer):
        def _make_slice_request(self, dims: Dims) -> FakeSliceRequestError:
            self._slice_request_count += 1
            return FakeSliceRequestError(
                id=self._slice_request_count, lock=self.lock
            )

    layer = FakeAsyncLayerError()
    [future] = layer_slicer.submit(layers=[layer], dims=Dims())

    done, _ = wait([future], timeout=DEFAULT_TIMEOUT_SECS)
    assert done, 'Test future did not complete within timeout.'
    with pytest.raises(RuntimeError, match='FakeSliceRequestError'):
        _wait_for_response(future)
    assert layer.loaded
    assert len(errors) == 1
    assert errors[0][0] is RuntimeError
    assert str(errors[0][1]) == 'FakeSliceRequestError'


def test_wait_includes_error_reporting(layer_slicer, monkeypatch):
    reporting = Event()
    release = Event()

    def report(*args):
        reporting.set()
        release.wait(DEFAULT_TIMEOUT_SECS)

    class FailedRead(FakeSliceRequest):
        def __call__(self):
            raise RuntimeError('read failed')

    layer = FakeAsyncLayer()
    layer._make_slice_request = lambda dims: FailedRead(1, layer.lock)
    monkeypatch.setattr(notification_manager, 'receive_error', report)
    [future] = layer_slicer.submit(layers=[layer], dims=Dims())
    try:
        assert reporting.wait(DEFAULT_TIMEOUT_SECS)
        with pytest.raises(TimeoutError):
            layer_slicer.wait_until_idle(timeout=0)
    finally:
        release.set()

    layer_slicer.wait_until_idle(timeout=DEFAULT_TIMEOUT_SECS)
    assert isinstance(future.exception(), RuntimeError)


def test_wait_until_idle(layer_slicer, single_threaded_executor):
    dims = Dims()
    layer = FakeAsyncLayer()

    with layer.lock:
        [slice_future] = layer_slicer.submit(layers=[layer], dims=dims)
        _wait_until_running(slice_future)
        # The slice task has started, but has not finished yet
        # because we are holding the layer's slicing lock.
        # We can't call wait_until_idle on this thread because we're
        # holding the layer's slice lock, so submit it to be executed
        # on another thread and also wait for it to start.
        wait_future = single_threaded_executor.submit(
            layer_slicer.wait_until_idle,
            timeout=DEFAULT_TIMEOUT_SECS,
        )
        _wait_until_running(wait_future)

    _wait_for_result(wait_future)
    assert not layer_slicer._active


def test_force_sync_on_sync_layer(layer_slicer):
    layer = FakeSyncLayer()

    with layer_slicer.force_sync():
        assert layer_slicer._force_sync
        futures = layer_slicer.submit(layers=[layer], dims=Dims())

    assert layer.slice_count == 1
    assert futures == []
    assert not layer_slicer._force_sync


def test_force_sync_on_async_layer(layer_slicer):
    layer = FakeAsyncLayer()

    with layer_slicer.force_sync():
        assert layer_slicer._force_sync
        futures = layer_slicer.submit(layers=[layer], dims=Dims())

    assert layer.slice_count == 1
    assert futures == []


def test_submit_with_one_3d_image(layer_slicer):
    np.random.seed(0)
    data = np.random.rand(8, 7, 6)
    lockable_data = LockableData(data)
    layer = Image(data=lockable_data, multiscale=False)
    dims = Dims(
        ndim=3,
        ndisplay=2,
        range=((0, 8, 1), (0, 7, 1), (0, 6, 1)),
        point=(2, 0, 0),
    )

    with lockable_data.lock:
        [future] = layer_slicer.submit(layers=[layer], dims=dims)
        assert not future.done()
    layer_result = _wait_for_response(future)[layer]
    np.testing.assert_equal(layer_result.image.view, data[2, :, :])


def test_submit_with_3d_labels(layer_slicer):
    np.random.seed(0)
    data = np.random.randint(20, size=(8, 7, 6))
    lockable_data = LockableData(data)
    layer = Labels(lockable_data, multiscale=False)
    dims = Dims(
        ndim=3,
        ndisplay=2,
        range=((0, 8, 1), (0, 7, 1), (0, 6, 1)),
        point=(2, 0, 0),
    )

    with lockable_data.lock:
        [future] = layer_slicer.submit(layers=[layer], dims=dims)
        assert not future.done()

    layer_result = _wait_for_response(future)[layer]
    np.testing.assert_equal(layer_result.image.view, data[2, :, :])


def test_submit_with_one_3d_points(layer_slicer):
    """ensure that async slicing of points does not block"""
    np.random.seed(0)
    num_points = 100
    data = np.rint(2.0 * np.random.rand(num_points, 3))
    layer = Points(data=data)

    # Note: We are directly accessing and locking the _data of layer. This
    #       forces a block to ensure that the async slicing call returns
    #       before slicing is complete.
    lockable_internal_data = LockableData(layer._data)
    layer._data = lockable_internal_data
    dims = Dims(
        ndim=3,
        ndisplay=2,
        range=((0, 3, 1), (0, 3, 1), (0, 3, 1)),
        point=(1, 0, 0),
    )

    with lockable_internal_data.lock:
        [future] = layer_slicer.submit(layers=[layer], dims=dims)
        assert not future.done()


def test_submit_after_shutdown_raises():
    layer_slicer = _LayerSlicer()
    layer_slicer._force_sync = False
    layer_slicer.shutdown()
    with pytest.raises(RuntimeError):
        layer_slicer.submit(layers=[FakeAsyncLayer()], dims=Dims())


def _record_ready(layer_slicer):
    groups = []
    layer_slicer.events.ready.connect(
        lambda event: groups.append(
            {ref(): response.id for ref, response in event.value.items()}
        )
    )
    return groups


def test_group_emits_after_both_reads(layer_slicer):
    first, second = FakeAsyncLayer(), FakeAsyncLayer()
    groups = _record_ready(layer_slicer)

    with second.lock:
        first_read, second_read = layer_slicer.submit(
            layers=[first, second], dims=Dims()
        )
        _wait_until_running(second_read)
        assert not first_read.done()
        assert not groups

    layer_slicer.wait_until_idle(timeout=DEFAULT_TIMEOUT_SECS)
    assert groups == [{first: 1, second: 1}]


def test_reload_updates_its_waiting_view_group(layer_slicer):
    first, second, newly_visible = (FakeAsyncLayer() for _ in range(3))
    groups = _record_ready(layer_slicer)
    dims = Dims(ndim=3)

    with first.lock:
        [reading] = layer_slicer.submit(layers=[first], dims=dims)
        _wait_until_running(reading)
        superseded, other = layer_slicer.submit(
            layers=[first, second], dims=dims, view_update=True
        )
        [replacement] = layer_slicer.submit(layers=[first], dims=dims)
        layer_slicer.submit(layers=[newly_visible], dims=dims)
        assert superseded.cancelled()
        assert not other.done()
        assert not replacement.done()

    layer_slicer.wait_until_idle(timeout=DEFAULT_TIMEOUT_SECS)
    assert groups == [{first: 1}, {first: 3, second: 1, newly_visible: 1}]


def test_view_submit_replaces_whole_waiting_view(layer_slicer):
    first, second = FakeAsyncLayer(), FakeAsyncLayer()
    groups = _record_ready(layer_slicer)
    dims = Dims(ndim=3)

    with first.lock:
        [reading] = layer_slicer.submit(layers=[first], dims=dims)
        _wait_until_running(reading)
        waiting = layer_slicer.submit(
            layers=[first, second], dims=dims, view_update=True
        )
        second.visible = False
        layer_slicer.submit(
            layers=[first, second], dims=dims, view_update=True
        )
        assert all(future.cancelled() for future in waiting)

    layer_slicer.wait_until_idle(timeout=DEFAULT_TIMEOUT_SECS)
    assert groups == [{first: 1}, {first: 3}]


def test_loaded_observer_replaces_the_whole_waiting_group(layer_slicer):
    first, second = FakeAsyncLayer(), FakeAsyncLayer()
    groups = _record_ready(layer_slicer)
    dims = Dims(ndim=3)
    mark_unloaded = first._set_unloaded_slice_id

    def submit_again(slice_id):
        mark_unloaded(slice_id)
        if slice_id == 1:
            layer_slicer.submit(
                layers=[first, second], dims=dims, view_update=True
            )

    first._set_unloaded_slice_id = submit_again
    superseded = layer_slicer.submit(
        layers=[first, second], dims=dims, view_update=True
    )
    assert all(future.cancelled() for future in superseded)
    layer_slicer.wait_until_idle(timeout=DEFAULT_TIMEOUT_SECS)
    assert second._last_slice_id == 2
    assert groups == [{first: 2, second: 2}]


def test_loaded_observer_reveals_hidden_peer(layer_slicer):
    visible, hidden = FakeAsyncLayer(), FakeAsyncLayer()
    hidden.visible = False
    dims = Dims(ndim=3)
    groups = _record_ready(layer_slicer)
    mark_unloaded = visible._set_unloaded_slice_id

    def reveal_peer(slice_id):
        mark_unloaded(slice_id)
        hidden.visible = True
        layer_slicer.submit(layers=[hidden], dims=dims)

    visible._set_unloaded_slice_id = reveal_peer
    layer_slicer.submit(layers=[visible, hidden], dims=dims, view_update=True)
    layer_slicer.wait_until_idle(timeout=DEFAULT_TIMEOUT_SECS)

    assert groups == [{visible: 1, hidden: 1}]
    assert hidden.slice_count == 0


@pytest.mark.parametrize(
    'method', ['_mark_slice_pending', '_set_unloaded_slice_id']
)
def test_failing_state_update_releases_dispatch(layer_slicer, method):
    first, failing = FakeAsyncLayer(), FakeAsyncLayer()

    def reject_request(slice_id):
        raise ValueError('rejected pending state')

    setattr(failing, method, reject_request)
    with pytest.raises(ValueError, match='rejected pending state'):
        layer_slicer.submit(layers=[first, failing], dims=Dims())

    [next_read] = layer_slicer.submit(layers=[first], dims=Dims())
    assert _wait_for_response(next_read)[first].id == 2
    layer_slicer.wait_until_idle(timeout=DEFAULT_TIMEOUT_SECS)


def test_invalidated_queued_read_does_not_hold_group(layer_slicer):
    first, second = FakeAsyncLayer(), FakeAsyncLayer()
    groups = _record_ready(layer_slicer)

    with first.lock:
        first_read, invalidated = layer_slicer.submit(
            layers=[first, second], dims=Dims()
        )
        _wait_until_running(first_read)
        layer_slicer.invalidate((second,))

    layer_slicer.wait_until_idle(timeout=DEFAULT_TIMEOUT_SECS)
    assert invalidated.cancelled()
    assert groups == [{first: 1}]


def test_executor_rejection_does_not_strand_group(layer_slicer, monkeypatch):
    first, second = FakeAsyncLayer(), FakeAsyncLayer()
    executor_submit = layer_slicer._executor.submit

    def reject_first(fn, group, task, threads):
        if task.layer() is first:
            raise RuntimeError('executor rejected read')
        return executor_submit(fn, group, task, threads)

    monkeypatch.setattr(layer_slicer._executor, 'submit', reject_first)
    monkeypatch.setattr(
        notification_manager, 'receive_error', lambda *args: None
    )
    failed, sibling = layer_slicer.submit(layers=[first, second], dims=Dims())

    with pytest.raises(RuntimeError, match='executor rejected read'):
        _wait_for_result(failed)
    assert first.loaded
    assert _wait_for_response(sibling)[second].id == 1
    layer_slicer.wait_until_idle(timeout=DEFAULT_TIMEOUT_SECS)


def test_failing_terminal_listener_does_not_strand_sibling(
    layer_slicer, monkeypatch
):
    first, second = FakeAsyncLayer(), FakeAsyncLayer()

    class FailedRead(FakeSliceRequest):
        def __call__(self):
            raise RuntimeError('read failed')

    def broken_listener(event):
        raise ValueError('listener failed')

    first._make_slice_request = lambda dims: FailedRead(1, first.lock)
    monkeypatch.setattr(
        notification_manager, 'receive_error', lambda *args: None
    )
    layer_slicer.events.failed.connect(broken_listener)
    failed, sibling = layer_slicer.submit(layers=[first, second], dims=Dims())
    with pytest.raises(RuntimeError, match='read failed'):
        _wait_for_result(failed)
    assert first.loaded
    assert _wait_for_response(sibling)[second].id == 1
    layer_slicer.wait_until_idle(timeout=DEFAULT_TIMEOUT_SECS)


@pytest.fixture
def parallel_slicer(monkeypatch, layer_slicer):
    with ThreadPoolExecutor(max_workers=2) as executor:
        monkeypatch.setattr(layer_slicer, '_executor', executor)
        monkeypatch.setattr(layer_slicer, '_max_reads', 2)
        yield layer_slicer
        layer_slicer.wait_until_idle(timeout=DEFAULT_TIMEOUT_SECS)


def test_sibling_reads_run_together_and_emit_one_group(parallel_slicer):
    first, second = FakeAsyncLayer(), FakeAsyncLayer()
    shown = _record_ready(parallel_slicer)
    with first.lock, second.lock:
        reads = parallel_slicer.submit(
            layers=[first, second], dims=Dims(), view_update=True
        )
        for read in reads:
            _wait_until_running(read)
        assert not shown
    parallel_slicer.wait_until_idle(timeout=DEFAULT_TIMEOUT_SECS)
    assert shown == [{first: 1, second: 1}]


def test_parallel_reads_of_disjoint_groups(parallel_slicer):
    slow, fast = FakeAsyncLayer(), FakeAsyncLayer()
    with slow.lock:
        [reading] = parallel_slicer.submit(layers=[slow], dims=Dims())
        _wait_until_running(reading)
        [independent] = parallel_slicer.submit(layers=[fast], dims=Dims())
        assert _wait_for_response(independent)[fast].id == 1
        assert not reading.done()


def test_group_starts_the_slowest_layer_first(layer_slicer):
    fast, slow = FakeAsyncLayer(), FakeAsyncLayer()
    layer_slicer._read_times[fast] = 0.1
    layer_slicer._read_times[slow] = 0.2

    with slow.lock:
        fast_read, slow_read = layer_slicer.submit(
            layers=[fast, slow], dims=Dims()
        )
        _wait_until_running(slow_read)
        assert not fast_read.running()

    assert _wait_for_response(fast_read)[fast].id == 1


def test_new_layer_cannot_pass_view_group(parallel_slicer):
    slow, added = FakeAsyncLayer(), FakeAsyncLayer()
    shown = _record_ready(parallel_slicer)
    with slow.lock:
        [reading] = parallel_slicer.submit(
            layers=[slow], dims=Dims(), view_update=True
        )
        _wait_until_running(reading)
        [addition] = parallel_slicer.submit(layers=[added], dims=Dims())
        assert not addition.running()
        assert not addition.done()
    parallel_slicer.wait_until_idle(timeout=DEFAULT_TIMEOUT_SECS)
    assert shown == [{slow: 1}, {added: 1}]


@dataclass(frozen=True)
class FakeDaskSliceRequest(FakeSliceRequest):
    def prepare_dask(self):
        return self, 4


class FakeDaskLayer(FakeAsyncLayer):
    def _make_slice_request(self, dims: Dims) -> FakeDaskSliceRequest:
        self._slice_request_count += 1
        return FakeDaskSliceRequest(self._slice_request_count, self.lock)


@pytest.mark.parametrize('bad_observer', [False, True])
def test_dask_admission_wakes_another_viewer(
    layer_slicer, monkeypatch, bad_observer
):
    budget = _DaskAdmission(lambda: 4)
    monkeypatch.setattr(slicer_module, 'DASK_ADMISSION', budget)
    monkeypatch.setattr(
        notification_manager, 'receive_error', lambda *args: None
    )
    other_slicer = _LayerSlicer()
    other_slicer._force_sync = False
    first, second = FakeDaskLayer(), FakeDaskLayer()

    def broken_wakeup():
        raise RuntimeError('wakeup failed')

    try:
        with first.lock:
            [reading] = layer_slicer.submit(layers=[first], dims=Dims())
            _wait_until_running(reading)
            if bad_observer:
                assert not budget.try_acquire(4, broken_wakeup)
            [waiting] = other_slicer.submit(layers=[second], dims=Dims())
            assert not waiting.running()
        assert _wait_for_response(reading)[first].id == 1
        assert _wait_for_response(waiting)[second].id == 1
    finally:
        other_slicer.shutdown()


def test_admission_charges_one_extra_single_chunk_read(
    layer_slicer, monkeypatch
):
    budget = _DaskAdmission(lambda: 4)
    monkeypatch.setattr(slicer_module, 'DASK_ADMISSION', budget)
    monkeypatch.setattr(
        FakeDaskSliceRequest, 'prepare_dask', lambda request: (request, 1)
    )
    # Other work holds the normal budget throughout both reads.
    assert budget.try_acquire(4, lambda: None)
    other_slicer = _LayerSlicer()
    other_slicer._force_sync = False
    first, second = FakeDaskLayer(), FakeDaskLayer()
    try:
        with first.lock:
            [reading] = layer_slicer.submit(layers=[first], dims=Dims())
            _wait_until_running(reading)
            assert budget._reserved == 5
            [waiting] = other_slicer.submit(layers=[second], dims=Dims())
            assert not waiting.running()
            assert not waiting.done()
        # The second viewer has no completion of its own to wake it.
        assert _wait_for_response(reading)[first].id == 1
        assert _wait_for_response(waiting)[second].id == 1
        assert budget._reserved == 4
    finally:
        other_slicer.shutdown()


def test_dask_admission_keeps_waiting_reads_replaceable(
    parallel_slicer, monkeypatch
):
    monkeypatch.setattr(
        slicer_module, 'DASK_ADMISSION', _DaskAdmission(lambda: 4)
    )
    slow, queued = FakeDaskLayer(), FakeDaskLayer()
    memory = FakeAsyncLayer()
    with slow.lock:
        [reading] = parallel_slicer.submit(layers=[slow], dims=Dims())
        _wait_until_running(reading)
        [old] = parallel_slicer.submit(layers=[queued], dims=Dims())
        [replacement] = parallel_slicer.submit(layers=[queued], dims=Dims())
        assert old.cancelled()
        [memory_read] = parallel_slicer.submit(layers=[memory], dims=Dims())
        assert _wait_for_response(memory_read)[memory].id == 1
        assert not replacement.running()
    assert _wait_for_response(replacement)[queued].id == 2


def _wait_until_running(future: Future):
    """Waits until the given future is running using a default finite timeout."""
    sleep_secs = 0.01
    total_sleep_secs = 0
    while not future.running():
        time.sleep(sleep_secs)
        total_sleep_secs += sleep_secs
        if total_sleep_secs > DEFAULT_TIMEOUT_SECS:
            raise TimeoutError(
                f'Future did not start running after a timeout of {DEFAULT_TIMEOUT_SECS} seconds.'
            )


# if remove quotes once we are Python 3.9+
def _wait_for_result(future: 'Future[Any]') -> Any:
    """Waits until the given future is finished returns its result."""
    return future.result(timeout=DEFAULT_TIMEOUT_SECS)


# remove quotes in types once we are python 3.9+ only.
def _wait_for_response(
    task: 'Future[dict[weakref.ReferenceType[Any], Any]]',
) -> dict:
    """Waits until the given slice task is finished and returns its result."""
    weak_result = _wait_for_result(task)
    result = {}
    for weak_layer, response in weak_result.items():
        if layer := weak_layer():
            result[layer] = response
    return result
