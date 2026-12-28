"""Scripting waits must settle the view before the next line of Python."""

import numpy as np
import pytest
from qtpy.QtCore import QCoreApplication, QEvent, QTimer

from napari._tests.utils import LockableData
from napari.settings import get_settings


@pytest.fixture
def viewer(make_napari_viewer, _fresh_settings):
    get_settings().experimental.async_ = True
    return make_napari_viewer()


def test_follow_queued_planes(viewer):
    data = np.arange(6 * 5 * 6).reshape(6, 5, 6)
    image = viewer.add_image(data)
    visual = viewer.window._qt_viewer.layer_to_visual[image]
    viewer.wait_for_slices(timeout=5)
    applied = []

    def queue_next():
        if image.loaded:
            plane = viewer.dims.current_step[0]
            applied.append(plane)
            if plane < 4:
                QTimer.singleShot(
                    0, lambda: viewer.dims.set_current_step(0, plane + 1)
                )

    image.events.loaded.connect(queue_next)
    viewer.dims.set_current_step(0, 1)
    # The worker is already idle, but the result still needs delivery.
    viewer._layer_slicer.wait_until_idle(timeout=5)
    viewer.wait_until_idle()

    assert applied == [1, 2, 3, 4]
    assert viewer.dims.current_step[0] == 4
    assert image.loaded
    np.testing.assert_array_equal(visual.node._data, data[4])


@pytest.mark.parametrize('use_async', [True, False])
def test_zoom_and_pan_during_tile_update(make_napari_viewer, use_async):
    get_settings().experimental.async_ = use_async
    viewer = make_napari_viewer()
    data = np.zeros((2048, 2048), dtype=np.uint8)
    data[:, 1024:] = 255
    image = viewer.add_image(
        [data, data[::2, ::2]], multiscale=True, contrast_limits=(0, 255)
    )
    camera = viewer.scene.camera
    camera.center = (0, 1024, 400)
    camera.zoom = 0.1
    viewer.wait_until_idle()
    assert image.data_level == 1

    def pan():
        if image.loaded and image.data_level == 0:
            camera.center = (0, 1024, 1600)

    event = image.events.loaded if use_async else image.events.set_data
    event.connect(pan)
    # An instance timer can run even if Qt reports no activity.
    timer = QTimer()
    timer.setSingleShot(True)
    timer.timeout.connect(lambda: setattr(camera, 'zoom', 2))
    timer.start(0)
    viewer.wait_until_idle()

    assert image.loaded
    assert image.data_level == 0
    assert image.corner_pixels[0, -1] <= 1600 <= image.corner_pixels[1, -1]
    visual = viewer.window._qt_viewer.layer_to_visual[image]
    np.testing.assert_array_equal(visual.node._data, 255)


def test_follow_layer_notification_and_reverted_camera(viewer):
    image = viewer.add_image(np.zeros((5, 8, 8)))
    camera = viewer.scene.camera

    def move_back():
        center = camera.center
        camera.center = (0, 1, 1)
        camera.center = center
        QTimer.singleShot(0, lambda: viewer.dims.set_current_step(0, 4))

    def change_opacity():
        image.opacity = 0.5
        QTimer.singleShot(0, move_back)

    QTimer.singleShot(0, change_opacity)
    viewer.wait_until_idle()
    assert viewer.dims.current_step[0] == 4
    assert image.loaded


def test_unrelated_activity_and_blocked_worker(viewer, make_napari_viewer):
    other = make_napari_viewer()
    data = LockableData(np.zeros((5, 8, 8)))
    image = other.add_image(data, contrast_limits=(0, 1))
    other.wait_for_slices(timeout=5)
    timer = QTimer()
    changes = []

    def update_other():
        image.opacity = 1 - image.opacity
        changes.append(image.opacity)

    timer.timeout.connect(update_other)

    with data.lock:
        other.dims.set_current_step(0, 4)
        timer.start(0)
        try:
            viewer.wait_until_idle()
            assert changes
            assert not image.loaded
        finally:
            timer.stop()

    other.wait_until_idle()
    assert image.loaded


def test_queued_plane_with_blocked_group_events(viewer):
    data = np.arange(6 * 5 * 6).reshape(6, 5, 6)
    image = viewer.add_image(data)
    visual = viewer.window._qt_viewer.layer_to_visual[image]
    viewer.dims.set_current_step(0, 0)
    viewer.dims.set_current_step(0, 2)
    QTimer.singleShot(0, lambda: viewer.dims.set_current_step(0, 3))

    # Group listeners can miss the change. The slicer still counts requests.
    with viewer.dims.events.blocker(), viewer.layers.events.blocker():
        viewer.wait_until_idle()

    assert viewer.dims.current_step[0] == 3
    assert image.loaded
    np.testing.assert_array_equal(visual.node._data, data[3])


def test_layer_changes_and_grid(make_napari_viewer):
    viewer = make_napari_viewer(show=True)
    viewer.add_image(np.zeros((8, 8)))

    def change_layout():
        viewer.add_points([[1, 2]])
        viewer.canvas.grid.enabled = True
        QTimer.singleShot(0, lambda: viewer.layers.pop(0))

    QTimer.singleShot(0, change_layout)
    viewer.wait_until_idle()
    assert viewer.canvas.grid.enabled
    assert len(viewer.layers) == 1
    assert viewer.layers[0].loaded
    assert viewer.layers[0] in viewer.window._qt_viewer.layer_to_visual


def test_timeout_and_cleanup(viewer, monkeypatch):
    image = viewer.add_image(np.zeros((5, 8, 8)))
    viewer.wait_until_idle()
    groups = (
        viewer.dims.events,
        viewer.scene.camera.events,
        viewer.canvas.grid.events,
        viewer.layers.events,
    )
    before = [group.callbacks for group in groups]
    now = 0
    monkeypatch.setattr('napari._qt.qt_viewer.monotonic', lambda: now)

    def notify():
        nonlocal now
        now += 1
        # Even an unchanged notification can trigger another callback.
        image.events.opacity(value=image.opacity)

    timer = QTimer()
    timer.timeout.connect(notify)
    timer.start(0)
    try:
        with pytest.raises(TimeoutError):
            viewer.wait_until_idle(timeout=3)
    finally:
        timer.stop()

    assert [group.callbacks for group in groups] == before
    viewer.wait_until_idle()
    assert [group.callbacks for group in groups] == before


def test_timeout_on_repeated_reload(viewer, monkeypatch):
    image = viewer.add_image(np.zeros((5, 8, 8)))
    viewer.wait_until_idle()
    now = 0

    def reload():
        nonlocal now
        if image.loaded:
            now += 1
            image.refresh()

    monkeypatch.setattr('napari._qt.qt_viewer.monotonic', lambda: now)
    image.events.loaded.connect(reload)
    try:
        image.refresh()
        with pytest.raises(TimeoutError):
            viewer.wait_until_idle(timeout=3)
    finally:
        image.events.loaded.disconnect(reload)

    viewer.wait_until_idle()
    assert image.loaded


def test_single_budget_across_gui_and_slicing(viewer, monkeypatch):
    image = viewer.add_image(np.zeros((5, 8, 8)))
    viewer.wait_until_idle()
    slicer = viewer._layer_slicer
    wait = slicer.wait_until_idle
    budgets = []
    now = 0

    def read(timeout):
        nonlocal now
        budgets.append(timeout)
        wait(timeout=timeout)
        now += 1

    def change_plane():
        nonlocal now
        now += 2
        viewer.dims.set_current_step(0, 4)

    monkeypatch.setattr('napari._qt.qt_viewer.monotonic', lambda: now)
    monkeypatch.setattr(slicer, 'wait_until_idle', read)
    QTimer.singleShot(0, change_plane)
    viewer.wait_until_idle(timeout=5)
    assert budgets == [5, 2]
    assert image.loaded


def test_deadline_includes_final_view_update(viewer, monkeypatch):
    now = 0
    monkeypatch.setattr('napari._qt.qt_viewer.monotonic', lambda: now)

    def slow_draw(event):
        nonlocal now
        now += 5

    monkeypatch.setattr(viewer.window._qt_viewer.canvas, 'on_draw', slow_draw)
    with pytest.raises(TimeoutError):
        viewer.wait_until_idle(timeout=5)


def test_invalid_timeout(viewer):
    for timeout in (0, -1, np.inf, np.nan):
        with pytest.raises(ValueError, match='finite and positive'):
            viewer.wait_until_idle(timeout=timeout)


def test_reject_from_worker(viewer, single_threaded_executor):
    future = single_threaded_executor.submit(viewer.wait_until_idle)
    with pytest.raises(RuntimeError, match='Qt thread'):
        future.result(timeout=5)


def test_reentrant_wait_and_capture(viewer, make_napari_viewer):
    other = make_napari_viewer()
    viewer.add_image(np.zeros((8, 8)))
    captured = []

    def callback():
        for target in (viewer, other):
            with pytest.raises(RuntimeError, match='recursively'):
                target.wait_until_idle()
        captured.append(viewer.screenshot(flash=False))

    QTimer.singleShot(0, callback)
    viewer.wait_until_idle()
    assert len(captured) == 1
    with (
        viewer.window._qt_viewer._capture(),
        pytest.raises(RuntimeError, match='capturing'),
    ):
        other.wait_until_idle()
    with (
        viewer._defer_slicing(),
        pytest.raises(RuntimeError, match='deferred'),
    ):
        other.wait_until_idle()
    other.wait_until_idle()


@pytest.mark.parametrize('use_async', [True, False])
def test_reject_inside_other_viewers_slice(make_napari_viewer, use_async):
    get_settings().experimental.async_ = use_async
    viewer = make_napari_viewer()
    other = make_napari_viewer()
    image = other.add_image(np.zeros((5, 8, 8)))
    other.wait_for_slices(timeout=5)
    rejected = []

    def callback():
        with pytest.raises(RuntimeError, match='Cannot wait'):
            viewer.wait_until_idle()
        rejected.append(image.loaded)

    event = image.events.loaded if use_async else image.events.set_data
    event.connect(callback)
    other.dims.set_current_step(0, 4)
    other.wait_for_slices(timeout=5)
    assert rejected == ([False, True] if use_async else [True])
    viewer.wait_until_idle()


@pytest.mark.parametrize('native', [False, True])
def test_close_during_dispatch(viewer, native):
    close = viewer.window._qt_window.close if native else viewer.close
    QTimer.singleShot(0, close)
    with pytest.raises(RuntimeError, match='closed'):
        viewer.wait_until_idle()
    if native:
        QCoreApplication.sendPostedEvents(
            viewer.window._qt_window, QEvent.Type.DeferredDelete
        )
    with pytest.raises(RuntimeError, match='closed'):
        viewer.wait_until_idle()


def test_ignored_close(viewer, monkeypatch):
    window = viewer.window._qt_window
    with monkeypatch.context() as patch:
        patch.setattr(window, 'closeEvent', lambda event: event.ignore())
        QTimer.singleShot(0, window.close)
        viewer.wait_until_idle()

    viewer.wait_until_idle()
