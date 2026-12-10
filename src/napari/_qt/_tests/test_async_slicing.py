# The tests in this module for the new style of async slicing in napari:
# https://napari.org/dev/naps/4-async-slicing.html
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
from napari.utils.events import Event, EventEmitter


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

    def record(*, layers, dims, force=False):
        submitted.append(
            (dims.current_step, [layer.data_level for layer in layers])
        )
        return submit(layers=layers, dims=dims, force=force)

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
def test_wait_until_idle_applies_slice_without_running_timer(
    make_napari_viewer, qtbot
):
    viewer = make_napari_viewer()
    data = np.arange(4 * 5 * 6).reshape(4, 5, 6)
    image = Image(data)
    vispy_layer = setup_viewer_for_async_slicing(viewer, image)

    viewer.dims.current_step = (2, 0, 0)
    QTimer.singleShot(0, lambda: viewer.dims.set_current_step(0, 3))
    viewer.wait_until_idle(timeout=5)

    assert viewer.dims.current_step[0] == 2
    assert image.loaded
    np.testing.assert_array_equal(vispy_layer.node._data, data[2])

    qtbot.waitUntil(lambda: viewer.dims.current_step[0] == 3)
    qtbot.waitUntil(lambda: image.loaded)
    np.testing.assert_array_equal(vispy_layer.node._data, data[3])


@pytest.mark.usefixtures('_enable_async')
def test_wait_until_idle_rejects_wait_from_loaded_callback(make_napari_viewer):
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
                viewer.wait_until_idle(timeout=5)
            except RuntimeError as error:
                errors.append(str(error))

    first.events.loaded.connect(request_next_plane)
    viewer.dims.set_current_step(0, 2)
    viewer.wait_until_idle(timeout=5)
    viewer.wait_until_idle(timeout=5)

    assert errors == ['Cannot wait for slices while applying slice updates']
    assert first.loaded
    assert second.loaded
    np.testing.assert_array_equal(first_visual.node._data, data[3])
    np.testing.assert_array_equal(second_visual.node._data, data[3] + 200)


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
    viewer.wait_until_idle(timeout=5)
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


def test_screenshot_waits_share_one_timeout(make_napari_viewer, monkeypatch):
    qt_viewer = make_napari_viewer().window._qt_viewer
    clock = iter((1.0, 4.0))
    wait_timeouts = []

    def wait_for_slices(timeout):
        wait_timeouts.append(timeout)
        if len(wait_timeouts) == 2:
            raise TimeoutError

    with monkeypatch.context() as patch:
        patch.setattr('napari._qt.qt_viewer.monotonic', lambda: next(clock))
        patch.setattr(qt_viewer, '_wait_until_slices_applied', wait_for_slices)
        with pytest.raises(TimeoutError, match='Slicing was too slow'):
            qt_viewer._prepare_screenshot()

    assert wait_timeouts == [5, 2]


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
