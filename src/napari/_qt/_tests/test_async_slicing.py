# The tests in this module for the new style of async slicing in napari:
# https://napari.org/dev/naps/4-async-slicing.html
import sys
import threading
from functools import partial

import numpy as np
import pytest
from qtpy.QtCore import QCoreApplication, QEvent, QObject, QTimer, Signal
from qtpy.QtGui import QImage, QPixmap
from vispy.visuals import VolumeVisual

from napari import Viewer
from napari._tests.utils import LockableData
from napari._vispy.layers.base import VispyBaseLayer
from napari._vispy.layers.image import VispyImageLayer
from napari._vispy.layers.points import VispyPointsLayer
from napari._vispy.layers.vectors import (
    VispyVectorsLayer,
    generate_vector_meshes_2D,
)
from napari.layers import Image, Layer, Points, Vectors
from napari.settings import get_settings
from napari.utils.events import Event, EventEmitter
from napari.utils.notifications import notification_manager


class GatedData(LockableData):
    """Signal when an array read reaches the lock."""

    def __init__(self, data: np.ndarray) -> None:
        super().__init__(data)
        self.read_started = threading.Event()

    def __getitem__(self, key):
        self.read_started.set()
        return super().__getitem__(key)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


@pytest.fixture
def _enable_async(_fresh_settings, make_napari_viewer):
    """
    This fixture depends on _fresh_settings and make_napari_viewer
    to enforce proper order of fixture execution.
    """
    from napari import settings

    settings.get_settings().experimental.async_ = True


@pytest.mark.usefixtures('_enable_async')
def test_async_slice_image_on_current_step_change(
    make_napari_viewer, qtbot, rng
):
    viewer = make_napari_viewer()
    data = rng.random((3, 4, 5))
    image = Image(data)
    vispy_image = setup_viewer_for_async_slicing(viewer, image)
    assert viewer.dims.current_step != (2, 0, 0)

    viewer.dims.current_step = (2, 0, 0)

    wait_until_vispy_image_data_equal(qtbot, vispy_image, data[2, :, :])


@pytest.mark.usefixtures('_enable_async')
def test_async_out_of_bounds_layer_loaded(make_napari_viewer, qtbot):
    """Check that images that are out of bounds when slicing appear loaded.

    See https://github.com/napari/napari/issues/7070.
    """
    viewer = make_napari_viewer()
    l0 = viewer.add_image(np.random.random((5, 5, 5)))
    l1 = viewer.add_image(np.random.random((5, 5, 5)), translate=(5, 0, 0))
    assert viewer.dims.nsteps == (10, 5, 5)

    def layer_loaded(ly):
        return ly.loaded

    for i in range(viewer.dims.nsteps[0]):
        viewer.dims.current_step = (i, 0, 0)
        qtbot.waitUntil(partial(layer_loaded, l0), timeout=500)
        qtbot.waitUntil(partial(layer_loaded, l1), timeout=500)


@pytest.mark.usefixtures('_enable_async')
def test_async_slice_image_on_order_change(make_napari_viewer, qtbot, rng):
    viewer = make_napari_viewer()
    data = rng.random((3, 5, 7))
    image = Image(data)
    vispy_image = setup_viewer_for_async_slicing(viewer, image)
    assert viewer.dims.order != (1, 0, 2)

    viewer.dims.order = (1, 0, 2)

    wait_until_vispy_image_data_equal(qtbot, vispy_image, data[:, 2, :])


@pytest.mark.usefixtures('_enable_async')
def test_async_slice_image_on_ndisplay_change(make_napari_viewer, qtbot, rng):
    viewer = make_napari_viewer()
    data = rng.random((3, 4, 5))
    image = Image(data)
    vispy_image = setup_viewer_for_async_slicing(viewer, image)
    assert viewer.dims.ndisplay != 3

    viewer.dims.ndisplay = 3

    wait_until_vispy_image_data_equal(qtbot, vispy_image, data)


@pytest.mark.usefixtures('_enable_async')
def test_async_slice_multiscale_image_on_pan(make_napari_viewer, qtbot, rng):
    viewer = make_napari_viewer()
    data = [rng.random((4, 8, 10)), rng.random((2, 4, 5))]
    image = Image(data)
    vispy_image = setup_viewer_for_async_slicing(viewer, image)

    # Force the image to be at the lower resolution, with #7870 this behavior
    # changed so that initial zoom was high, resulting in data_level=0.
    # Likely due to better sequencing of async slicing.
    viewer.scene.camera.zoom = 0.1
    viewer.window._qt_viewer.canvas.on_draw(None)

    # Check that we're initially slicing the middle of the first dimension
    # over the whole of lowest resolution image.
    assert viewer.dims.not_displayed == (0,)
    assert viewer.dims.current_step[0] == 1
    assert image._data_level == 1
    np.testing.assert_equal(image.corner_pixels, [[0, 0, 0], [0, 3, 4]])

    # Simulate panning to the left by changing the corner pixels in the last
    # dimension, which corresponds to x/columns, then triggering a reload.
    image.corner_pixels = np.array([[0, 0, 0], [0, 3, 2]])
    image.events.reload(Event('reload', layer=image))

    wait_until_vispy_image_data_equal(qtbot, vispy_image, data[1][0, 0:4, 0:3])


@pytest.mark.usefixtures('_enable_async')
def test_async_slice_multiscale_image_on_zoom(qtbot, make_napari_viewer, rng):
    viewer = make_napari_viewer()
    data = [rng.random((4, 8, 10)), rng.random((2, 4, 5))]
    image = Image(data)
    vispy_image = setup_viewer_for_async_slicing(viewer, image)

    # Force the image to be at the lower resolution, with #7870 this behavior
    # changed so that initial zoom was high, resulting in data_level=0.
    # Likely due to better sequencing of async slicing.
    viewer.scene.camera.zoom = 0.1
    viewer.window._qt_viewer.canvas.on_draw(None)

    # Check that we're initially slicing the middle of the first dimension
    # over the whole of lowest resolution image.
    assert viewer.dims.not_displayed == (0,)
    assert viewer.dims.current_step[0] == 1
    assert image._data_level == 1
    np.testing.assert_equal(image.corner_pixels, [[0, 0, 0], [0, 3, 4]])

    # Simulate zooming into the middle of the higher resolution image.
    image._data_level = 0
    image.corner_pixels = np.array([[0, 2, 3], [0, 5, 6]])
    image.events.reload(Event('reload', layer=image))

    wait_until_vispy_image_data_equal(qtbot, vispy_image, data[0][1, 2:6, 3:7])


@pytest.mark.usefixtures('_enable_async')
def test_async_first_multiscale_slice_is_coarse_and_centered(
    make_napari_viewer, qtbot, monkeypatch
):
    viewer = make_napari_viewer(show=True)
    # Only an initialized canvas repaints synchronously on resize.
    canvas = viewer.window._qt_viewer.canvas._scene_canvas.native
    qtbot.waitUntil(canvas.isValid)

    submitted = []
    submit = viewer._layer_slicer.submit

    def record(*, layers, dims, force=False, view_update=False):
        submitted.append(
            (dims.current_step, [layer.data_level for layer in layers])
        )
        return submit(
            layers=layers, dims=dims, force=force, view_update=view_update
        )

    monkeypatch.setattr(viewer._layer_slicer, 'submit', record)

    data = [np.zeros((8, 256 // 2**i, 256 // 2**i)) for i in range(3)]
    layer = viewer.add_image(data, multiscale=True)
    qtbot.waitUntil(lambda: layer.loaded)

    assert submitted[0] == (viewer.dims.current_step, [2])


@pytest.mark.usefixtures('_enable_async')
def test_async_slice_points_on_current_step_change(make_napari_viewer, qtbot):
    viewer = make_napari_viewer()
    data = np.array(
        [
            [0, 2, 3],
            [1, 3, 4],
            [2, 4, 5],
            [3, 5, 6],
            [4, 6, 7],
        ]
    )
    points = Points(data)
    vispy_points = setup_viewer_for_async_slicing(viewer, points)
    assert viewer.dims.current_step != (3, 0, 0)

    viewer.dims.current_step = (3, 0, 0)

    wait_until_vispy_points_data_equal(qtbot, vispy_points, np.array([[5, 6]]))


@pytest.mark.usefixtures('_enable_async')
def test_async_slice_points_on_point_change(make_napari_viewer, qtbot):
    viewer = make_napari_viewer()
    # Define data so that slicing at 1.6 in the first dimension should match the
    # second point, but won't if that index is prematurely rounded as for other
    # layers.
    data = np.array(
        [
            [0, 2, 3],
            [1.4, 3, 4],
            [2.4, 4, 5],
            [3.4, 5, 6],
            [4, 6, 7],
        ]
    )
    points = Points(data)
    vispy_points = setup_viewer_for_async_slicing(viewer, points)
    assert viewer.dims.point != (1.6, 0, 0)

    viewer.dims.point = (1.6, 0, 0)

    wait_until_vispy_points_data_equal(qtbot, vispy_points, np.array([[3, 4]]))


@pytest.mark.usefixtures('_enable_async')
def test_async_slice_image_loaded(make_napari_viewer, qtbot, rng):
    viewer = make_napari_viewer()
    data = rng.random((3, 4, 5))
    lockable_data = LockableData(data)
    layer = Image(lockable_data, multiscale=False)
    vispy_layer = setup_viewer_for_async_slicing(viewer, layer)

    assert layer.loaded
    assert viewer.dims.current_step != (2, 0, 0)

    with lockable_data.lock:
        viewer.dims.current_step = (2, 0, 0)
        assert not layer.loaded

    qtbot.waitUntil(lambda: layer.loaded)

    np.testing.assert_allclose(vispy_layer.node._data, data[2, :, :])


@pytest.mark.usefixtures('_enable_async')
def test_refresh_keeps_plane_selected_by_unloaded_callback(
    make_napari_viewer, qtbot
):
    viewer = make_napari_viewer()
    data = np.arange(5 * 6 * 7).reshape(5, 6, 7)
    image = Image(data)
    visual = setup_viewer_for_async_slicing(viewer, image)

    def select_plane():
        if not image.loaded:
            viewer.dims.set_current_step(0, 3)

    image.events.loaded.connect(select_plane)
    # The callback replaces the pending refresh before the worker starts.
    assert viewer.dims.current_step[0] == 2
    image.refresh()
    qtbot.waitUntil(lambda: image.loaded)

    assert viewer.dims.current_step[0] == 3
    assert image.loaded
    np.testing.assert_array_equal(visual.node._data, data[3])


@pytest.mark.usefixtures('_enable_async')
def test_wait_for_slices_applies_slice_without_running_timer(
    make_napari_viewer, qtbot
):
    viewer = make_napari_viewer()
    data = np.arange(4 * 5 * 6).reshape(4, 5, 6)
    image = Image(data)
    vispy_layer = setup_viewer_for_async_slicing(viewer, image)

    viewer.dims.current_step = (2, 0, 0)
    QTimer.singleShot(0, lambda: viewer.dims.set_current_step(0, 3))
    viewer.wait_for_slices(timeout=5)

    assert viewer.dims.current_step[0] == 2
    assert image.loaded
    np.testing.assert_array_equal(vispy_layer.node._data, data[2])

    qtbot.waitUntil(lambda: viewer.dims.current_step[0] == 3)
    qtbot.waitUntil(lambda: image.loaded)
    np.testing.assert_array_equal(vispy_layer.node._data, data[3])


@pytest.mark.usefixtures('_enable_async')
@pytest.mark.parametrize(
    'wait', [Viewer.wait_for_slices, Viewer.wait_until_idle]
)
def test_close_during_slice_delivery(make_napari_viewer, wait):
    viewer = make_napari_viewer()
    image = viewer.add_image(np.zeros((5, 8, 8)))
    viewer.add_image(np.zeros((5, 8, 8)))
    viewer.wait_for_slices(timeout=5)

    def close():
        if image.loaded:
            viewer.close()

    image.events.loaded.connect(close)
    viewer.dims.set_current_step(0, 4)
    with pytest.raises(RuntimeError, match='closed'):
        wait(viewer, timeout=5)


@pytest.mark.usefixtures('_enable_async')
@pytest.mark.parametrize(
    'wait', [Viewer.wait_for_slices, Viewer.wait_until_idle]
)
def test_wait_delivers_failure(make_napari_viewer, monkeypatch, wait):
    viewer = make_napari_viewer()
    image = Image(np.zeros((3, 4, 5)))
    setup_viewer_for_async_slicing(viewer, image)
    make_request = image._slicing_state._make_slice_request
    errors = []
    completed = []

    def failing_request(dims):
        def read():
            raise RuntimeError('read failed')

        read.id = make_request(dims).id
        return read

    def on_loaded():
        if image.loaded:
            with pytest.raises(RuntimeError, match='applying slice updates'):
                viewer.wait_for_slices(timeout=0)
            completed.append(threading.current_thread())

    image.events.loaded.connect(on_loaded)
    monkeypatch.setattr(
        image._slicing_state, '_make_slice_request', failing_request
    )
    monkeypatch.setattr(
        notification_manager,
        'receive_error',
        lambda *args: errors.append(str(args[1])),
    )
    viewer.dims.set_current_step(0, 2)
    wait(viewer, timeout=5)

    assert image.loaded
    assert errors == ['read failed']
    assert completed == [threading.main_thread()]


@pytest.mark.usefixtures('_enable_async')
def test_wait_for_slices_only_updates_this_viewer(make_napari_viewer):
    first = make_napari_viewer()
    second = make_napari_viewer()
    data = np.arange(4 * 5 * 6).reshape(4, 5, 6)
    first_image, second_image = Image(data), Image(data)
    setup_viewer_for_async_slicing(first, first_image)
    setup_viewer_for_async_slicing(second, second_image)
    first.dims.set_current_step(0, 2)
    second.dims.set_current_step(0, 3)

    # Both responses are posted. A zero timeout still delivers ready slices.
    first._layer_slicer.wait_until_idle(timeout=5)
    second._layer_slicer.wait_until_idle(timeout=5)
    first.wait_for_slices(timeout=0)
    assert first_image.loaded
    assert not second_image.loaded
    second.wait_for_slices(timeout=0)
    assert second_image.loaded


@pytest.mark.usefixtures('_enable_async')
def test_wait_for_slices_does_not_draw(make_napari_viewer, monkeypatch):
    viewer = make_napari_viewer()
    image = Image(np.zeros((4, 64, 64)))
    setup_viewer_for_async_slicing(viewer, image)

    def unexpected_draw(*args):
        pytest.fail('Waiting for slices triggered a draw')

    with monkeypatch.context() as patch:
        patch.setattr(
            viewer.window._qt_viewer.canvas, 'on_draw', unexpected_draw
        )
        viewer.dims.set_current_step(0, 2)
        viewer.wait_for_slices(timeout=5)
    assert image.loaded


@pytest.mark.usefixtures('_enable_async')
def test_wait_for_slices_includes_requests_from_loaded_callback(
    make_napari_viewer,
):
    viewer = make_napari_viewer()
    data = np.arange(4 * 5 * 6).reshape(4, 5, 6)
    first = Image(data)
    second = Image(data + 200)
    first_visual = setup_viewer_for_async_slicing(viewer, first)
    second_visual = setup_viewer_for_async_slicing(viewer, second)
    errors = []

    def request_next_plane():
        if first.loaded and viewer.dims.current_step[0] == 2:
            viewer.dims.set_current_step(0, 3)
            try:
                viewer.wait_for_slices(timeout=5)
            except RuntimeError as error:
                errors.append(str(error))
            # The next read can finish before Qt has delivered its result.
            viewer._layer_slicer.wait_until_idle(timeout=5)

    first.events.loaded.connect(request_next_plane)
    viewer.dims.set_current_step(0, 2)
    viewer.wait_for_slices(timeout=5)

    assert errors == ['Cannot wait for slices while applying slice updates']
    assert viewer.dims.current_step[0] == 3
    assert first.loaded
    assert second.loaded
    np.testing.assert_array_equal(first_visual.node._data, data[3])
    np.testing.assert_array_equal(second_visual.node._data, data[3] + 200)


@pytest.mark.usefixtures('_enable_async')
def test_wait_for_slices_times_out_on_repeated_requests(
    make_napari_viewer, monkeypatch
):
    viewer = make_napari_viewer()
    image = Image(np.zeros((4, 5, 6)))
    setup_viewer_for_async_slicing(viewer, image)

    def request_next_plane():
        if image.loaded:
            plane = viewer.dims.current_step[0]
            viewer.dims.set_current_step(0, (plane + 1) % 4)

    image.events.loaded.connect(request_next_plane)
    viewer.dims.set_current_step(0, 2)
    clock = iter((0.0, 2.0, 5.0))
    try:
        with monkeypatch.context() as patch:
            patch.setattr(
                'napari._qt.qt_viewer.monotonic', lambda: next(clock)
            )
            with pytest.raises(TimeoutError):
                viewer.wait_for_slices(timeout=5)
    finally:
        image.events.loaded.disconnect(request_next_plane)

    assert viewer.dims.current_step[0] == 0
    viewer.wait_for_slices(timeout=5)
    assert image.loaded


@pytest.mark.usefixtures('_enable_async')
@pytest.mark.parametrize('when_loaded', [False, True])
def test_reject_wait_and_capture_during_slice_update(
    make_napari_viewer, when_loaded
):
    viewer = make_napari_viewer()
    image = Image(np.zeros((4, 64, 64)))
    setup_viewer_for_async_slicing(viewer, image)
    canvas = viewer.window._qt_viewer.canvas
    camera = viewer.scene.camera
    initial = canvas.size, camera.center, camera.zoom
    roi = np.array([[0, 0], [20, 0], [20, 20], [0, 20]]) - 0.5
    sizes = []
    rejected = []

    def on_loaded():
        if image.loaded != when_loaded:
            return
        for call in (
            lambda: viewer.wait_for_slices(timeout=1),
            lambda: viewer.screenshot(size=(48, 64)),
            lambda: viewer.screenshot(canvas_only=False),
            lambda: viewer.export_rois([roi]),
        ):
            with pytest.raises(RuntimeError, match='Cannot wait'):
                call()
            rejected.append(image.loaded)

    image.events.loaded.connect(on_loaded)
    canvas._scene_canvas.events.resize.connect(lambda e: sizes.append(e.size))
    viewer.dims.set_current_step(0, 2)
    viewer.wait_for_slices(timeout=5)

    assert rejected == [when_loaded] * 4
    assert not sizes
    assert (canvas.size, camera.center, camera.zoom) == initial
    assert image.loaded


def test_reject_wait_and_capture_off_qt_thread(
    make_napari_viewer, single_threaded_executor
):
    viewer = make_napari_viewer()
    for call in (viewer.wait_for_slices, viewer.screenshot):
        future = single_threaded_executor.submit(call)
        with pytest.raises(RuntimeError, match='Qt thread'):
            future.result(timeout=5)


def test_reject_recursive_capture_during_draw(make_napari_viewer, monkeypatch):
    viewer = make_napari_viewer()
    viewer.add_image(np.zeros((64, 64)))
    canvas = viewer.window._qt_viewer.canvas

    def draw(event):
        with pytest.raises(RuntimeError, match='capturing'):
            viewer.wait_for_slices()
        with pytest.raises(RuntimeError, match='capturing'):
            viewer.screenshot()
        raise ValueError('draw failed')

    with monkeypatch.context() as patch:
        patch.setattr(canvas, 'on_draw', draw)
        with pytest.raises(ValueError, match='draw failed'):
            viewer.screenshot(size=(48, 64))

    viewer.wait_for_slices(timeout=0)


@pytest.mark.usefixtures('_enable_async')
def test_export_applies_plane_requested_by_multiscale_tile(
    make_napari_viewer, qtbot
):
    viewer = make_napari_viewer(show=True)
    canvas = viewer.window._qt_viewer.canvas
    qtbot.waitUntil(canvas.native.isValid)
    data = np.zeros((4, 256, 256), dtype=np.uint8)
    data[3] = 255
    image = viewer.add_image(
        [data, data[:, ::2, ::2]], multiscale=True, contrast_limits=(0, 255)
    )
    viewer.dims.set_current_step(0, 2)
    viewer.scene.camera.zoom = 0.1
    canvas.on_draw()
    viewer.wait_for_slices(timeout=5)
    assert image.data_level == 1

    def request_next_plane():
        if image.loaded and image.data_level == 0:
            viewer.dims.set_current_step(0, 3)

    image.events.loaded.connect(request_next_plane)
    # Fitting the export requests the full-resolution tile for plane 2.
    frame = viewer.export_figure(scale_factor=2)

    assert viewer.dims.current_step[0] == 3
    # Fractional display scaling can round the size by one pixel.
    np.testing.assert_allclose(frame.shape, (512, 512, 4), atol=1)
    height, width = frame.shape[:2]
    np.testing.assert_array_equal(frame[height // 2, width // 2, :3], 255)


@pytest.mark.usefixtures('_enable_async')
@pytest.mark.parametrize('canvas_only', [True, False])
def test_screenshot_applies_slices_before_draw_and_capture(
    make_napari_viewer, monkeypatch, canvas_only
):
    viewer = make_napari_viewer()
    data = np.arange(4 * 8 * 12).reshape(4, 8, 12)
    image = Image([data, data[::2, ::2, ::2]], multiscale=True, rgb=False)
    vispy_layer = setup_viewer_for_async_slicing(viewer, image)
    image.locked_data_level = 0
    viewer.wait_for_slices(timeout=5)
    qt_viewer = viewer.window._qt_viewer
    original_draw = qt_viewer.canvas.on_draw

    def draw_and_change_slice(event):
        assert image.loaded
        assert image._slice_input.displayed == list(viewer.dims.displayed)
        original_draw(event)
        viewer.dims.set_current_step(0, 2)

    def assert_slice_applied():
        assert image.loaded
        np.testing.assert_array_equal(vispy_layer.node._data, data[2].T)

    def grab_framebuffer():
        assert_slice_applied()
        return QImage(1, 1, QImage.Format.Format_RGBA8888)

    def grab_window():
        assert_slice_applied()
        return QPixmap(1, 1)

    with monkeypatch.context() as patch:
        patch.setattr(qt_viewer.canvas, 'on_draw', draw_and_change_slice)
        viewer.dims.order = (0, 2, 1)
        if canvas_only:
            patch.setattr(
                qt_viewer.canvas.native, 'grabFramebuffer', grab_framebuffer
            )
            viewer.export_figure()
        else:
            patch.setattr(viewer.window._qt_window, 'grab', grab_window)
            viewer.screenshot(canvas_only=False, flash=False)


@pytest.mark.usefixtures('_enable_async')
def test_screenshot_follows_pan_from_tile_callback(make_napari_viewer, qtbot):
    viewer = make_napari_viewer(show=True)
    canvas = viewer.window._qt_viewer.canvas
    qtbot.waitUntil(canvas.native.isValid)
    data = np.full((2048, 2048), 255, dtype=np.uint8)
    data[:, :1024] = 120
    image = viewer.add_image(
        [data, data[::2, ::2]], multiscale=True, contrast_limits=(0, 255)
    )
    camera = viewer.scene.camera
    camera.zoom = 0.1
    canvas.on_draw()
    viewer.wait_for_slices(timeout=5)
    assert image.data_level == 1

    def pan_after_tile():
        if image.loaded and image.data_level == 0:
            camera.center = (0, 1024, 1600)

    image.events.loaded.connect(pan_after_tile)
    camera.center = (0, 1024, 400)
    camera.zoom = 2
    frame = viewer.screenshot()
    image.events.loaded.disconnect(pan_after_tile)
    h, w = frame.shape[:2]
    np.testing.assert_array_equal(frame[h // 2, w // 2, :3], 255)
    assert image.loaded


@pytest.mark.usefixtures('_enable_async')
def test_screenshot_waits_share_one_timeout(make_napari_viewer, monkeypatch):
    viewer = make_napari_viewer()
    qt_viewer = viewer.window._qt_viewer
    image = Image(np.zeros((5, 5, 6)))
    setup_viewer_for_async_slicing(viewer, image)
    viewer.dims.set_current_step(0, 0)
    slicer = viewer._layer_slicer
    now = 0.0
    timeouts = []
    original_wait = slicer.wait_until_idle

    def record_wait(timeout):
        timeouts.append(timeout)
        original_wait(timeout=timeout)

    def advance(event):
        nonlocal now
        now += 2
        viewer.dims.set_current_step(0, viewer.dims.current_step[0] + 1)

    with monkeypatch.context() as patch:
        patch.setattr('napari._qt.qt_viewer.monotonic', lambda: now)
        patch.setattr(slicer, 'wait_until_idle', record_wait)
        patch.setattr(qt_viewer.canvas, 'on_draw', advance)
        with pytest.raises(TimeoutError, match='Slicing was too slow'):
            viewer.screenshot(flash=False)

    assert timeouts == [5, 3, 1]
    viewer.wait_for_slices(timeout=5)
    assert image.loaded


@pytest.mark.usefixtures('_enable_async')
@pytest.mark.parametrize('fail_on', [0, 1])
def test_export_rois_restores_view_on_timeout(
    make_napari_viewer, monkeypatch, fail_on
):
    viewer = make_napari_viewer()
    setup_viewer_for_async_slicing(viewer, Image(np.zeros((100, 100))))
    canvas = viewer.window._qt_viewer.canvas
    camera = viewer.scene.camera
    initial = canvas.size, camera.center, camera.zoom
    roi = np.array([[0, 0], [20, 0], [20, 20], [0, 20]]) - 0.5
    captures = []

    def grab():
        captures.append(canvas.size)
        return QImage(1, 1, QImage.Format.Format_RGBA8888)

    def wait(timeout):
        if len(captures) == fail_on:
            raise TimeoutError

    with monkeypatch.context() as patch:
        patch.setattr(canvas.native, 'grabFramebuffer', grab)
        patch.setattr(viewer._layer_slicer, 'wait_until_idle', wait)
        with pytest.raises(TimeoutError, match='Slicing was too slow'):
            viewer.export_rois([roi, roi + 10], scale=2)

    assert captures == [(40, 40)] * fail_on
    assert (canvas.size, camera.center, camera.zoom) == initial
    viewer.wait_for_slices(timeout=5)


def test_screenshot_restores_view_on_resize_error(
    make_napari_viewer, monkeypatch
):
    viewer = make_napari_viewer()
    viewer.add_image(np.zeros((100, 100)))
    canvas = viewer.window._qt_viewer.canvas
    camera = viewer.scene.camera
    initial = canvas.size, camera.center, camera.zoom
    size_property = type(canvas).size

    def resize(canvas, size):
        size_property.__set__(canvas, size)
        if canvas.size != initial[0]:
            raise ValueError('resize failed')

    monkeypatch.setattr(type(canvas), 'size', size_property.setter(resize))
    with pytest.raises(ValueError, match='resize failed'):
        viewer.screenshot(size=(48, 64), scale=2)
    assert (canvas.size, camera.center, camera.zoom) == initial
    viewer.wait_for_slices(timeout=0)


def test_screenshot_resize_does_not_request_intermediate_slice(
    make_napari_viewer, monkeypatch
):
    viewer = make_napari_viewer()
    image = viewer.add_image(np.zeros((8, 8)))
    canvas = viewer.window._qt_viewer.canvas
    original_size = canvas.size
    size_property = type(canvas).size
    layer_draws = 0

    def resize_and_draw(canvas, size):
        size_property.__set__(canvas, size)
        if canvas.size != original_size:
            canvas.on_draw()

    def record_draw(**kwargs):
        nonlocal layer_draws
        layer_draws += 1

    with monkeypatch.context() as patch:
        patch.setattr(
            type(canvas), 'size', size_property.setter(resize_and_draw)
        )
        patch.setattr(image, '_update_draw', record_draw)
        patch.setattr(
            canvas.native,
            'grabFramebuffer',
            lambda: QImage(1, 1, QImage.Format.Format_RGBA8888),
        )
        viewer.screenshot(size=(48, 64))

    assert layer_draws == 1


@pytest.mark.usefixtures('_enable_async')
def test_async_slice_vectors_on_current_step_change(make_napari_viewer, qtbot):
    viewer = make_napari_viewer()
    data = np.array(
        [
            [[0, 2, 3], [1, 2, 2]],
            [[2, 4, 5], [0, -3, 3]],
            [[4, 6, 7], [3, 0, -2]],
        ]
    )
    vectors = Vectors(data)
    vispy_vectors = setup_viewer_for_async_slicing(viewer, vectors)
    assert viewer.dims.current_step != (2, 0, 0)

    viewer.dims.current_step = (2, 0, 0)

    wait_until_vispy_vectors_data_equal(
        qtbot, vispy_vectors, np.array([[[2, 4, 5], [0, -3, 3]]])
    )


@pytest.mark.usefixtures('_enable_async')
def test_async_slice_two_layers_shutdown(make_napari_viewer):
    """See https://github.com/napari/napari/issues/6685"""
    viewer = make_napari_viewer()
    # To reproduce the issue, we need two points layers where the second has
    # some non-zero coordinates.
    viewer.add_points()
    points = viewer.add_points()
    points.add([[1, 2]])

    viewer.close()


@pytest.mark.usefixtures('_enable_async')
def test_async_slice_response_applied_on_main_thread(
    make_napari_viewer, qtbot, rng, monkeypatch
):
    viewer = make_napari_viewer()
    image = Image(rng.random((3, 4, 5)))
    setup_viewer_for_async_slicing(viewer, image)

    ready_threads = []
    viewer._layer_slicer.events.ready.connect(
        lambda _: ready_threads.append(threading.current_thread())
    )
    update_threads = []
    update_slice_response = image._slicing_state._update_slice_response

    def record_update_thread(response):
        update_threads.append(threading.current_thread())
        update_slice_response(response)

    monkeypatch.setattr(
        image._slicing_state, '_update_slice_response', record_update_thread
    )

    viewer.dims.current_step = (2, 0, 0)

    qtbot.waitUntil(lambda: bool(update_threads))
    assert threading.main_thread() not in ready_threads
    assert set(update_threads) == {threading.main_thread()}


@pytest.mark.usefixtures('_enable_async')
def test_async_slice_failure_updates_loaded_on_main_thread(
    make_napari_viewer, qtbot, rng, monkeypatch
):
    viewer = make_napari_viewer()
    image = Image(rng.random((3, 4, 5)))
    setup_viewer_for_async_slicing(viewer, image)
    sibling = Image(rng.random((3, 4, 5)))
    sibling_visual = setup_viewer_for_async_slicing(viewer, sibling)

    errors = []
    loaded_threads = []
    make_request = image._slicing_state._make_slice_request

    def record_error(exctype, error, traceback):
        errors.append(error)

    def update_loaded():
        if image.loaded:
            loaded_threads.append(threading.current_thread())

    def failing_request(dims):
        def read():
            raise RuntimeError('failed to read slice')

        read.id = make_request(dims).id
        return read

    monkeypatch.setattr(notification_manager, 'receive_error', record_error)
    monkeypatch.setattr(
        image._slicing_state, '_make_slice_request', failing_request
    )
    image.events.loaded.connect(update_loaded)

    viewer.dims.set_current_step(0, 2)
    assert not image.loaded
    qtbot.waitUntil(lambda: image.loaded and bool(errors))
    wait_until_vispy_image_data_equal(qtbot, sibling_visual, sibling.data[2])

    assert len(errors) == 1
    assert str(errors[0]) == 'failed to read slice'
    assert loaded_threads == [threading.main_thread()]


@pytest.mark.usefixtures('_enable_async')
def test_async_slice_listener_error_does_not_strand_sibling(
    make_napari_viewer, qtbot, monkeypatch
):
    viewer = make_napari_viewer()
    volume = np.arange(60, dtype=np.float32).reshape(3, 4, 5)
    with viewer._layer_slicer.force_sync():
        first = viewer.add_image(volume, contrast_limits=(0, 60))
        sibling = viewer.add_image(volume, contrast_limits=(0, 60))
        viewer.dims.set_current_step(0, 0)
    sibling_visual = viewer.window._qt_viewer.layer_to_visual[sibling]
    errors = []

    def broken_listener():
        raise ValueError('set_data listener failed')

    first.events.set_data.connect(broken_listener)
    monkeypatch.setattr(
        notification_manager,
        'receive_error',
        lambda *args: errors.append(str(args[1])),
    )
    with monkeypatch.context() as patch:
        # VisPy's event handler saves callback exceptions for interactive use.
        # Restore those globals so the traceback does not retain this viewer.
        for attr in ('last_type', 'last_value', 'last_traceback'):
            patch.setattr(sys, attr, None, raising=False)
        try:
            viewer.dims.set_current_step(0, 2)
            wait_until_vispy_image_data_equal(qtbot, sibling_visual, volume[2])
        finally:
            first.events.set_data.disconnect(broken_listener)

    assert first.loaded
    assert sibling.loaded
    assert errors == ['set_data listener failed']


@pytest.mark.usefixtures('_enable_async')
@pytest.mark.parametrize(
    'view_change',
    [
        'force_sync',
        'remove_readd',
        'reorder',
        'toggle_async',
        'auxiliary_refresh',
    ],
)
def test_async_slice_pending_during_view_change(
    make_napari_viewer, qtbot, view_change
):
    viewer = make_napari_viewer()
    volume = np.arange(60, dtype=np.float32).reshape(3, 4, 5)
    data = GatedData(volume)
    image = Image(data, contrast_limits=(0, 60))
    visual = setup_viewer_for_async_slicing(viewer, image)
    slicer = viewer._layer_slicer
    with slicer.force_sync():
        viewer.dims.set_current_step(0, 0)
    data.read_started.clear()

    presented = []
    image.events.set_data.connect(
        lambda: presented.append(image._slice.image.raw.copy())
    )
    with data.lock:
        viewer.dims.set_current_step(0, 2)
        assert data.read_started.wait(5)

        if view_change == 'reorder':
            viewer.dims.order = (1, 0, 2)
            expected = volume[:, viewer.dims.current_step[1], :]
        elif view_change == 'remove_readd':
            viewer.layers.remove(image)
            with slicer.force_sync():
                viewer.add_layer(image)
            visual = viewer.window._qt_viewer.layer_to_visual[image]
            expected = volume[viewer.dims.current_step[0]]
        elif view_change == 'toggle_async':
            data.read_started.clear()
            get_settings().experimental.async_ = False
            assert not data.read_started.is_set()
            assert not image.loaded
            expected = volume[2]
        elif view_change == 'auxiliary_refresh':
            image.refresh(data_displayed=False)
            assert not image.loaded
            expected = volume[2]
        else:
            with slicer.force_sync():
                viewer.dims.set_current_step(0, 0)
            expected = volume[0]
        completes_asynchronously = view_change in {
            'reorder',
            'toggle_async',
            'auxiliary_refresh',
        }
        if not completes_asynchronously:
            presented.clear()

    slicer.wait_until_idle(timeout=5)
    QCoreApplication.processEvents()
    if completes_asynchronously:
        assert len(presented) == 1
        np.testing.assert_array_equal(presented[0], expected)
    else:
        assert not presented
    assert image.loaded
    wait_until_vispy_image_data_equal(qtbot, visual, expected)


@pytest.mark.usefixtures('_enable_async')
def test_queued_slice_does_not_follow_layer_to_another_viewer(
    make_napari_viewer,
):
    first = make_napari_viewer()
    second = make_napari_viewer()
    volume = np.arange(60, dtype=np.float32).reshape(3, 4, 5)
    image = Image(volume, contrast_limits=(0, 60))
    setup_viewer_for_async_slicing(first, image)
    first.dims.set_current_step(0, 2)
    first._layer_slicer.wait_until_idle(timeout=5)
    assert not image.loaded

    first.layers.remove(image)
    visual = setup_viewer_for_async_slicing(second, image)
    with second._layer_slicer.force_sync():
        second.dims.set_current_step(0, 0)
    QCoreApplication.processEvents()

    assert image.loaded
    np.testing.assert_array_equal(visual.node._data, volume[0])


@pytest.mark.usefixtures('_enable_async')
def test_disabling_async_preserves_queued_data_replacement(
    make_napari_viewer, qtbot
):
    viewer = make_napari_viewer()
    image = Image(np.zeros((3, 4, 5)), contrast_limits=(0, 1))
    visual = setup_viewer_for_async_slicing(viewer, image)

    image.data = np.ones_like(image.data)
    viewer._layer_slicer.wait_until_idle(timeout=5)
    assert not image.loaded

    get_settings().experimental.async_ = False

    wait_until_vispy_image_data_equal(qtbot, visual, image.data[0])
    assert image.loaded


@pytest.mark.usefixtures('_enable_async')
def test_disabling_async_from_loaded_callback_finishes_presentation(
    make_napari_viewer, qtbot
):
    viewer = make_napari_viewer()
    volume = np.arange(60, dtype=np.float32).reshape(3, 4, 5)
    with viewer._layer_slicer.force_sync():
        first = viewer.add_image(volume, contrast_limits=(0, 60))
        second = viewer.add_image(volume, contrast_limits=(0, 60))
        viewer.dims.set_current_step(0, 0)
    visuals = viewer.window._qt_viewer.layer_to_visual

    def disable_async():
        if first.loaded:
            get_settings().experimental.async_ = False

    first.events.loaded.connect(disable_async)
    viewer.dims.set_current_step(0, 2)

    wait_until_vispy_image_data_equal(qtbot, visuals[first], volume[2])
    wait_until_vispy_image_data_equal(qtbot, visuals[second], volume[2])
    assert not get_settings().experimental.async_


@pytest.mark.usefixtures('_enable_async')
def test_async_slice_revalidates_after_loaded_callback(
    make_napari_viewer, qtbot
):
    viewer = make_napari_viewer()
    volume = np.arange(60, dtype=np.float32).reshape(3, 4, 5)
    image = Image(volume, contrast_limits=(0, 60))
    visual = setup_viewer_for_async_slicing(viewer, image)
    slicer = viewer._layer_slicer
    with slicer.force_sync():
        viewer.dims.set_current_step(0, 0)

    presented = []
    image.events.set_data.connect(
        lambda: presented.append(image._slice.image.raw.copy())
    )

    def replace_in_loaded_callback():
        if image.loaded:
            image.events.loaded.disconnect(replace_in_loaded_callback)
            with slicer.force_sync():
                viewer.dims.set_current_step(0, 0)

    image.events.loaded.connect(replace_in_loaded_callback)
    viewer.dims.set_current_step(0, 2)
    qtbot.waitUntil(lambda: image.loaded)
    assert len(presented) == 1
    np.testing.assert_array_equal(presented[0], volume[0])
    wait_until_vispy_image_data_equal(qtbot, visual, volume[0])


def test_callback_emitting_signal_of_deleted_qobject_is_disconnected(qapp):
    class Source(QObject):
        signal = Signal()

        def emit_signal(self):
            self.signal.emit()

    source = Source()
    emitter = EventEmitter(type_name='test')
    emitter.connect(source.emit_signal)

    source.deleteLater()
    QCoreApplication.sendPostedEvents(source, QEvent.Type.DeferredDelete)
    emitter()

    assert not emitter.callbacks


def setup_viewer_for_async_slicing(
    viewer: Viewer,
    layer: Layer,
) -> VispyBaseLayer:
    # Initially force synchronous slicing so any slicing caused
    # by adding the layer finishes before any other slicing starts.
    with viewer._layer_slicer.force_sync():
        # Add the layer and get the corresponding vispy layer.
        layer = viewer.add_layer(layer)
        vispy_layer = viewer.window._qt_viewer.layer_to_visual[layer]

    return vispy_layer


def wait_until_vispy_image_data_equal(
    qtbot, vispy_layer: VispyImageLayer, expected_data: np.ndarray
) -> None:
    def assert_vispy_image_data_equal() -> None:
        node = vispy_layer.node
        data = (
            node._last_data if isinstance(node, VolumeVisual) else node._data
        )
        # Vispy node data may have been post-processed (e.g. through a colormap),
        # so check that values are close rather than exactly equal.
        np.testing.assert_allclose(data, expected_data)

    qtbot.waitUntil(assert_vispy_image_data_equal)


def wait_until_vispy_points_data_equal(
    qtbot, vispy_layer: VispyPointsLayer, expected_data: np.ndarray
) -> None:
    def assert_vispy_points_data_equal() -> None:
        positions = vispy_layer.node._subvisuals[0]._data['a_position']
        # Flip the coordinates because vispy uses xy instead of rc ordering.
        # Also only take the number of dimensions expected since vispy points
        # are always 3D even when displaying 2D slices.
        data = positions[:, -expected_data.shape[1] :: -1]
        np.testing.assert_array_equal(data, expected_data)

    qtbot.waitUntil(assert_vispy_points_data_equal)


def wait_until_vispy_vectors_data_equal(
    qtbot, vispy_layer: VispyVectorsLayer, expected_data: np.ndarray
) -> None:
    def assert_vispy_vectors_data_equal() -> None:
        displayed = expected_data[..., -2:]
        exp_vertices, exp_faces = generate_vector_meshes_2D(
            displayed, 1, 1, 'triangle'
        )
        meshdata = vispy_layer.node._meshdata
        vertices = meshdata.get_vertices()
        faces = meshdata.get_faces()
        # invert for vispy
        np.testing.assert_array_equal(vertices, exp_vertices[..., ::-1])
        np.testing.assert_array_equal(faces, exp_faces)

    qtbot.waitUntil(assert_vispy_vectors_data_equal)
