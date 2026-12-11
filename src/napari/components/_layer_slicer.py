"""Handles the logic of asynchronously slicing of multiple layers.

See the NAP for more details: https://napari.org/dev/naps/4-async-slicing.html
"""

from __future__ import annotations

import logging
import weakref
from collections import deque
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial
from threading import Condition
from time import perf_counter
from typing import (
    TYPE_CHECKING,
    Any,
    Protocol,
    runtime_checkable,
)

from napari.layers import Layer
from napari.layers.utils._slice_input import _SliceInput, _ThickNDSlice
from napari.settings import get_settings
from napari.settings._experimental import resolve_async_slicing_workers
from napari.utils._dask_utils import DASK_ADMISSION
from napari.utils.events.event import EmitterGroup, Event

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable

    from napari.components import Dims

# Layers that can be asynchronously sliced must be able to make
# a slice request that can be called and will produce a slice
# response. The request and response types are coupled but will
# vary per layer type, which means that the values of the dictionary
# result cannot be fixed to a single type.


class _SliceRequest(Protocol):
    id: int

    def __call__(self) -> Any: ...


@runtime_checkable
class _AsyncSliceable(Protocol):
    """The methods needed for async slicing to be supported on a layer.

    These methods are private to avoid inflating the public API of
    layers while async slicing is being developed.
    """

    def _make_slice_request(self, dims: Dims) -> _SliceRequest:
        """Makes a callable slice request that returns a response.

        This method should run quickly, as it is expected to run on the main thread.
        Slower parts of slicing should be moved into the callable request, which can
        be run off the main thread.
        The request should capture any state it needs from a layer to generate
        the response and should not modify any of that state. In combination with
        other design choices, this allows us to avoid using locks while slicing.
        """

    def _update_slice_response(self, response: Any) -> None:
        """Passes through a completed slice response.

        This method should run on the main thread and is mostly needed to update
        slice state on layers.
        """

    def _set_unloaded_slice_id(self, slice_id: int) -> None:
        """Sets the ID associated with the latest slice request.

        This is needed to support ``Layer.loaded`` in async slicing.
        This could be done at the end of ``_make_slice_request``, but was separated
        to avoid mutations in that method and to clarify responsibilities.
        """


@dataclass(eq=False)
class _SliceTask:
    layer: weakref.ReferenceType[Layer]
    request: _SliceRequest
    threads: int = 0
    future: Future[dict] = field(default_factory=Future)
    response: Any = None
    error: BaseException | None = None


@dataclass(eq=False)
class _SliceGroup:
    view: _SliceInput
    tasks: dict[weakref.ReferenceType[Layer], _SliceTask]
    view_update: bool
    unread: int = 0


class _LayerSlicer:
    """Schedule synchronous and asynchronous layer slicing for a viewer.

    Async requests for one view are grouped so the consumer can present them
    together. A waiting group can be replaced by a newer view or merged with
    compatible reloads. Once a group starts, it reserves its layers until
    its events have been emitted and its futures settled. A started full view
    update also holds back reloads of layers outside that group.

    The experimental worker preference limits concurrent reads per viewer.
    The limit is set when the slicer is constructed, so preference changes
    apply to new viewers. Reads using napari's shared Dask pool also reserve
    estimated thread demand against a budget shared across viewers.

    Events may be emitted from the main thread or a worker. Consumers that
    update GUI state must hand off to the main thread, as QtViewer does.

    Events
    ------
    ready
        Emitted once for a completed group with successful reads. The event's
        ``value`` maps weak references to layers to their slice responses.
        Consumers must check that a response is still valid before applying it.
    failed
        Carries a weak layer reference as ``layer`` and a ``request_id`` for a
        failed read or a cancelled latest request. These identify the load to
        complete even when there is no response to apply.
    """

    def __init__(self) -> None:
        self.events = EmitterGroup(source=self, ready=Event, failed=Event)
        settings = get_settings().experimental
        self._max_reads = resolve_async_slicing_workers(
            settings.async_slicing_workers
        )
        self._executor: Executor = ThreadPoolExecutor(
            max_workers=self._max_reads
        )
        self._force_sync = not settings.async_
        # Protects scheduler state. Loaded observers run outside this lock;
        # _submitting keeps dispatch paused while they run and may resubmit.
        self._lock = Condition()
        self._waiting: list[_SliceGroup] = []
        self._active: set[_SliceGroup] = set()
        self._busy_layers: set[weakref.ReferenceType[Layer]] = set()
        self._queued: deque[tuple[_SliceGroup, _SliceTask]] = deque()
        self._unfinished: set[Future[dict]] = set()
        self._reads = 0
        self._read_times: weakref.WeakKeyDictionary[Layer, float] = (
            weakref.WeakKeyDictionary()
        )
        self._submitting = 0
        self._shutdown = False
        self._view_update_id = 0
        self._latest: weakref.WeakKeyDictionary[Layer, int] = (
            weakref.WeakKeyDictionary()
        )
        self._discard_through: weakref.WeakKeyDictionary[Layer, int] = (
            weakref.WeakKeyDictionary()
        )

    @contextmanager
    def force_sync(self) -> Generator[None, None, None]:
        """Run new submissions synchronously within this main-thread context.

        A synchronous submission invalidates older async requests for the
        same layers. Reads already in progress may still finish.
        """
        previous = self._force_sync
        self._force_sync = True
        try:
            yield
        finally:
            self._force_sync = previous

    def wait_until_idle(self, timeout: float | None = None) -> None:
        """Wait for reads, event emission, and release of group reservations.

        Qt may still have responses queued for presentation. Call outside
        slicer event and future callbacks, which must return before their
        group can become idle.

        Parameters
        ----------
        timeout : float or None
            Maximum time to wait, in seconds. None waits indefinitely.

        Raises
        ------
        TimeoutError
            If the slicer is still busy at the end of the timeout.
        """
        with self._lock:
            if not self._lock.wait_for(
                lambda: not self._unfinished and not self._active,
                timeout=timeout,
            ):
                raise TimeoutError(
                    f'Slicing {len(self._unfinished)} tasks did not complete '
                    f'within timeout ({timeout}s).'
                )

    def submit(
        self,
        *,
        layers: Iterable[Layer],
        dims: Dims,
        force: bool = False,
        view_update: bool = False,
    ) -> list[Future[dict]]:
        """Submit layers for slicing at one view. Call from the main thread.

        Parameters
        ----------
        layers : iterable of Layer
            Layers to slice. Invisible layers update their slice input
            synchronously and defer reading until shown.
        dims : Dims
            Dimensions of the view to slice. Async requests capture this view
            before notifying loaded-state observers.
        force : bool
            For synchronous layers, set the slice input and refresh the
            display from the existing slice, even if the input is unchanged.
        view_update : bool
            A submission for the whole viewer replaces all waiting work.
            Other submissions can update a waiting group at the same view.

        Returns
        -------
        list of Future
            One future per async request, or an empty list for synchronous
            slicing. A successful future returns a single-entry mapping of
            its weak layer reference to its response after the ready event.
            Pending requests may be cancelled. Failed reads set an exception
            on the corresponding future.
        """
        with self._lock:
            if self._shutdown:
                raise RuntimeError('cannot schedule new slices after shutdown')

        layers = tuple(dict.fromkeys(layers))
        sync_layers: Iterable[Layer]
        if self._force_sync:
            tasks = {}
            sync_layers = layers
            view = None
        else:
            # Loaded observers may change the live dims and submit again.
            dims = dims.model_copy()
            view = _SliceInput(
                ndisplay=dims.ndisplay,
                order=dims.order,
                world_slice=_ThickNDSlice.from_dims(dims),
                world_units=dims.units,
            )
            tasks = {}
            sync_layers = []
            for layer in layers:
                state = layer._slicing_state
                if isinstance(state, _AsyncSliceable) and layer.visible:
                    weak_layer = weakref.ref(layer)
                    if weak_layer not in tasks:
                        request = state._make_slice_request(dims)
                        prepare_dask = getattr(request, 'prepare_dask', None)
                        request, threads = (
                            prepare_dask()
                            if prepare_dask is not None
                            else (request, 0)
                        )
                        tasks[weak_layer] = _SliceTask(
                            weak_layer, request, threads
                        )
                else:
                    # Even hidden layers need the new sync slice input so a
                    # subsequent visibility change can load the correct view.
                    sync_layers.append(layer)

        with self._lock:
            self._submitting += 1
            if view_update:
                self._view_update_id += 1
            view_update_id = self._view_update_id
            for layer in layers:
                if (task := tasks.get(weakref.ref(layer))) is not None:
                    self._latest[layer] = task.request.id
                    self._unfinished.add(task.future)
                    task.future.add_done_callback(
                        partial(
                            self._on_task_done, task.layer, task.request.id
                        )
                    )
            if view_update:
                replaced = [
                    task
                    for waiting in self._waiting
                    for task in waiting.tasks.values()
                ]
                self._waiting = []
                if tasks:
                    assert view is not None
                    self._waiting.append(_SliceGroup(view, tasks.copy(), True))
            elif tasks:
                assert view is not None
                replaced = self._queue(_SliceGroup(view, tasks, False))
            else:
                replaced = []

        try:
            # Publish built-in layers' pending state before the first observer
            # can edit a sibling. Other states use the original protocol below.
            for layer in layers:
                if (task := tasks.get(weakref.ref(layer))) is not None:
                    mark_pending = getattr(
                        layer._slicing_state, '_mark_slice_pending', None
                    )
                    if mark_pending is not None:
                        mark_pending(task.request.id)

            if sync_layers:
                self.invalidate(sync_layers)

            # The entire group is already waiting. A loaded observer can
            # replace it, and the outer submit must leave the newer IDs alone.
            for layer in layers:
                task = tasks.get(weakref.ref(layer))
                if (
                    task is not None
                    and not task.future.cancelled()
                    and self._latest.get(layer) == task.request.id
                ):
                    layer._slicing_state._set_unloaded_slice_id(
                        task.request.id
                    )
        finally:
            try:
                for task in replaced:
                    self._cancel_pending(task)
            finally:
                with self._lock:
                    self._submitting -= 1
                self._dispatch()

        for layer in sync_layers:
            if view_update_id != self._view_update_id:
                break  # a callback already submitted a newer view
            if self._latest.get(layer) != self._discard_through.get(layer):
                continue  # a callback requested this layer asynchronously
            layer._slice_dims(dims=dims, force=force)

        return [task.future for task in tasks.values()]

    def _queue(self, group: _SliceGroup) -> list[_SliceTask]:
        """Install the replacement before cancelling any future. Hold the lock."""
        replaced = []
        waiting = []
        position = None
        # Keep the caller's tasks dictionary separate from the merged group:
        # submit returns futures only for the requests it just created.
        incoming = group.tasks
        group.tasks = incoming.copy()
        for other in self._waiting:
            overlaps = not other.tasks.keys().isdisjoint(incoming)
            if group.view == other.view and (overlaps or other.view_update):
                if position is None:
                    position = len(waiting)
                group.view_update |= other.view_update
                for layer, task in other.tasks.items():
                    if layer in incoming:
                        replaced.append(task)
                    else:
                        group.tasks[layer] = task
            else:
                if overlaps and not other.view_update:
                    for layer in other.tasks.keys() & incoming.keys():
                        replaced.append(other.tasks.pop(layer))
                if other.tasks:
                    waiting.append(other)
        waiting.insert(len(waiting) if position is None else position, group)
        self._waiting = waiting
        return replaced

    def invalidate(self, layers: Iterable[Layer]) -> None:
        """Discard outstanding responses for the given layers.

        Cancel waiting requests and record a cutoff for consumers checking
        queued or emitted responses. Reads already in progress may finish,
        and later submissions can still produce valid responses.
        """
        with self._lock:
            weak_layers = set()
            for layer in layers:
                if (request_id := self._latest.get(layer)) is not None:
                    self._discard_through[layer] = request_id
                    weak_layers.add(weakref.ref(layer))
            cancelled = []
            for group in self._waiting:
                for weak_layer in group.tasks.keys() & weak_layers:
                    cancelled.append(group.tasks.pop(weak_layer))
            self._waiting = [group for group in self._waiting if group.tasks]
        for task in cancelled:
            self._cancel_pending(task)
        self._dispatch()

    @staticmethod
    def _cancel_pending(task: _SliceTask) -> None:
        # These tasks never reach the executor. Complete the cancellation
        # handshake ourselves so concurrent.futures.wait also sees them.
        if task.future.cancel():
            task.future.set_running_or_notify_cancel()

    def _is_outdated(self, layer: Layer, request_id: int) -> bool:
        """Check data and view invalidation before installing a response."""
        with self._lock:
            return (
                self._shutdown
                or request_id <= self._discard_through.get(layer, -1)
                or layer._slicing_state._is_for_outdated_data(request_id)
            )

    def _reserve_threads(self, task: _SliceTask) -> int | None:
        """Check shared Dask capacity for a read. Hold the slicer lock.

        A positive return value is the reservation to release when the read
        finishes. Zero means the read needs no reservation. None means it
        must wait, and the admission controller will wake the dispatcher
        when capacity becomes available.
        """
        layer = task.layer()
        if (
            not task.threads
            or task.future.cancelled()
            or layer is None
            or task.request.id <= self._discard_through.get(layer, -1)
        ):
            return 0
        if DASK_ADMISSION.try_acquire(task.threads, self._dispatch):
            return task.threads
        return None

    def _take_read(self) -> tuple[_SliceGroup, _SliceTask, int] | None:
        """Take an eligible read from a started group or start a group. Hold the lock."""
        for index, (group, task) in enumerate(self._queued):
            if (threads := self._reserve_threads(task)) is not None:
                del self._queued[index]
                return group, task, threads

        if any(group.view_update for group in self._active):
            # In particular, a newly visible layer may not yet be a member
            # of the active view update. Its new plane must not pass it.
            return None
        for index, group in enumerate(self._waiting):
            if group.tasks.keys().isdisjoint(self._busy_layers):
                # With fewer slots than layers, the slowest reads should
                # have a chance to overlap the rest of the group.
                tasks = sorted(
                    group.tasks.values(), key=self._read_time, reverse=True
                )
                for task in tasks:
                    if (threads := self._reserve_threads(task)) is None:
                        continue
                    del self._waiting[index]
                    self._active.add(group)
                    self._busy_layers.update(group.tasks)
                    group.unread = len(group.tasks)
                    self._queued.extend(
                        (group, other) for other in tasks if other is not task
                    )
                    return group, task, threads
            if group.view_update:
                break
        return None

    def _read_time(self, task: _SliceTask) -> float:
        layer = task.layer()
        return 0.0 if layer is None else self._read_times.get(layer, 0.0)

    def _dispatch(self) -> None:
        """Start reads while slots are free. The thread pool never runs inline."""
        while True:
            finished = []
            wakeups: set[Callable[[], None]] = set()
            with self._lock:
                while (
                    self._reads < self._max_reads
                    and not self._submitting
                    and not self._shutdown
                ):
                    if (read := self._take_read()) is None:
                        break
                    group, task, threads = read
                    try:
                        self._executor.submit(self._read, group, task, threads)
                    except Exception as error:  # noqa: BLE001 - delivered via the future
                        if threads:
                            wakeups.update(DASK_ADMISSION.release(threads))
                        if task.future.set_running_or_notify_cancel():
                            task.error = error
                        group.unread -= 1
                        if not group.unread:
                            finished.append(group)
                    else:
                        self._reads += 1
            self._wake_dispatchers(wakeups)
            if not finished:
                return
            for group in finished:
                self._emit(group)

    def _read(
        self, group: _SliceGroup, task: _SliceTask, threads: int
    ) -> None:
        layer = task.layer()
        with self._lock:
            skip = (
                self._shutdown
                or layer is None
                or task.request.id <= self._discard_through.get(layer, -1)
            )
        del layer
        if skip:
            task.future.cancel()
        duration = None
        if task.future.set_running_or_notify_cancel():
            start = perf_counter()
            try:
                task.response = task.request()
            except BaseException as error:  # noqa: BLE001 - delivered via the future
                task.error = error
            duration = perf_counter() - start
        with self._lock:
            if duration is not None and (layer := task.layer()) is not None:
                self._read_times[layer] = duration
            self._reads -= 1
            group.unread -= 1
            done = not group.unread
        if threads:
            self._wake_dispatchers(DASK_ADMISSION.release(threads))
        if done:
            self._emit(group)
        self._dispatch()

    def _wake_dispatchers(
        self, callbacks: Iterable[Callable[[], None]]
    ) -> None:
        for wake in callbacks:
            if wake == self._dispatch:
                continue  # the caller already dispatches on this slicer
            try:
                wake()
            except Exception as error:  # noqa: BLE001 - unrelated viewers still need to wake
                self._report_error(error)

    def _emit(self, group: _SliceGroup) -> None:
        responses = {
            task.layer: task.response
            for task in group.tasks.values()
            if task.response is not None
        }
        ready_error = None
        try:
            if responses and not self._shutdown:
                self.events.ready(value=responses)
        except BaseException as error:  # noqa: BLE001 - delivered via the futures
            ready_error = error
            self._report_error(error)
        finally:
            try:
                for task in group.tasks.values():
                    if not task.future.running():
                        continue
                    if (error := task.error or ready_error) is not None:
                        if not self._shutdown:
                            self._finish_without_response(
                                task.layer, task.request.id
                            )
                        if task.error is not None:
                            self._report_error(task.error)
                        task.future.set_exception(error)
                    elif len(group.tasks) == 1:
                        task.future.set_result(responses)
                    else:
                        task.future.set_result({task.layer: task.response})
            finally:
                self._release_group(group)

    def _release_group(self, group: _SliceGroup) -> None:
        """Release the group's layers after emission and future settlement."""
        with self._lock:
            self._active.remove(group)
            self._busy_layers.difference_update(group.tasks)
            self._lock.notify_all()

    def _on_task_done(
        self,
        weak_layer: weakref.ReferenceType[Layer],
        request_id: int,
        future: Future[dict],
    ) -> None:
        """Handle completion of a slice future.

        If the cancelled request is still the latest, finish its load.
        This callback can run on the main thread or a worker.
        """
        try:
            if future.cancelled():
                with self._lock:
                    needs_completion = (
                        not self._shutdown
                        and (layer := weak_layer()) is not None
                        and self._latest.get(layer) == request_id
                    )
                if needs_completion:
                    self._finish_without_response(weak_layer, request_id)
        finally:
            with self._lock:
                self._unfinished.discard(future)
                self._lock.notify_all()

    def _finish_without_response(
        self, weak_layer: weakref.ReferenceType[Layer], request_id: int
    ) -> None:
        event = Event('failed', layer=weak_layer, request_id=request_id)
        try:
            self.events.failed(event)
        except Exception as error:  # noqa: BLE001 - other futures still need to complete
            self._report_error(error)
        if not event.handled and (layer := weak_layer()) is not None:
            try:
                layer._slicing_state._update_loaded_slice_id(request_id)
            except Exception as error:  # noqa: BLE001 - a loaded observer may fail
                self._report_error(error)

    @staticmethod
    def _report_error(error: BaseException) -> None:
        from napari.utils.notifications import notification_manager

        try:
            notification_manager.receive_error(
                type(error), error, error.__traceback__
            )
        except Exception:
            logging.getLogger(__name__).exception(
                'Error reporting a slice failure'
            )

    def shutdown(self) -> None:
        """Shut down slicing for this viewer. Call from the main thread.

        Cancel pending work, wait for running reads, and disconnect event
        observers. Subsequent submissions raise RuntimeError.
        """
        with self._lock:
            if self._shutdown:
                return
            self._shutdown = True
            DASK_ADMISSION.discard(self._dispatch)
            cancelled = [
                task
                for group in self._waiting
                for task in group.tasks.values()
            ]
            self._waiting.clear()
            finished = []
            for group, task in self._queued:
                cancelled.append(task)
                group.unread -= 1
                if not group.unread:
                    finished.append(group)
            self._queued.clear()
        for task in cancelled:
            self._cancel_pending(task)
        for group in finished:
            self._emit(group)
        self._executor.shutdown(wait=True)
        self.events.disconnect()
        self.events.ready.disconnect()
        self.events.failed.disconnect()
