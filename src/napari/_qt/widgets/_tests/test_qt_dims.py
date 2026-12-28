import os
from sys import platform
from unittest.mock import patch

import numpy as np
import pytest
from qtpy.QtCore import QEvent, QPointF, Qt
from qtpy.QtGui import QMouseEvent
from qtpy.QtWidgets import QApplication

from napari._qt.qt_resources import get_stylesheet
from napari._qt.widgets.qt_dims import QtDims
from napari.components import Dims
from napari.components.dims import AxisLockedError


def test_creating_view(qtbot):
    """
    Test creating dims view.
    """
    ndim = 4
    dims = Dims(ndim=ndim)
    view = QtDims(dims)

    qtbot.addWidget(view)

    # Check that the dims model has been appended to the dims view
    assert view.dims == dims

    # Check the number of displayed sliders is two less than the number of
    # dimensions
    assert view.nsliders == view.dims.ndim
    assert np.sum(view._displayed_sliders) == view.dims.ndim - 2
    assert np.all(
        [
            s.isVisibleTo(view) == d
            for s, d in zip(
                view.slider_widgets, view._displayed_sliders, strict=False
            )
        ]
    )


def test_changing_ndim(qtbot):
    """
    Test changing the number of dimensions
    """
    ndim = 4
    view = QtDims(Dims(ndim=ndim))

    qtbot.addWidget(view)

    # Check that adding dimensions adds sliders
    view.dims.ndim = 5
    assert view.nsliders == view.dims.ndim
    assert np.sum(view._displayed_sliders) == view.dims.ndim - 2
    assert np.all(
        [
            s.isVisibleTo(view) == d
            for s, d in zip(
                view.slider_widgets, view._displayed_sliders, strict=False
            )
        ]
    )

    # Check that removing dimensions removes sliders
    view.dims.ndim = 2
    assert view.nsliders == view.dims.ndim
    assert np.sum(view._displayed_sliders) == view.dims.ndim - 2
    assert np.all(
        [
            s.isVisibleTo(view) == d
            for s, d in zip(
                view.slider_widgets, view._displayed_sliders, strict=False
            )
        ]
    )


def test_changing_focus(qtbot):
    """Test changing focus updates the dims.last_used prop."""
    # Initialize to 0th axis
    ndim = 2
    view = QtDims(Dims(ndim=ndim))
    qtbot.addWidget(view)
    assert view.dims.last_used == 0
    view.dims._focus_down()
    view.dims._focus_up()
    assert view.dims.last_used == 0

    view.dims.ndim = 5
    view.dims.last_used = 2
    assert view.dims.last_used == 2
    view.dims._focus_down()
    assert view.dims.last_used == 1
    view.dims._focus_up()
    assert view.dims.last_used == 2
    view.dims._focus_up()
    assert view.dims.last_used == 0
    view.dims._focus_down()
    assert view.dims.last_used == 2


def test_changing_display(qtbot):
    """
    Test changing the displayed property of an axis
    """
    ndim = 4
    view = QtDims(Dims(ndim=ndim))
    qtbot.addWidget(view)

    assert view.nsliders == view.dims.ndim
    assert np.sum(view._displayed_sliders) == view.dims.ndim - 2
    assert np.all(
        [
            s.isVisibleTo(view) == d
            for s, d in zip(
                view.slider_widgets, view._displayed_sliders, strict=False
            )
        ]
    )

    # Check changing displayed removes a slider
    view.dims.ndisplay = 3
    assert view.nsliders == view.dims.ndim
    assert np.sum(view._displayed_sliders) == view.dims.ndim - 3
    assert np.all(
        [
            s.isVisibleTo(view) == d
            for s, d in zip(
                view.slider_widgets, view._displayed_sliders, strict=False
            )
        ]
    )


def test_slider_values(qtbot):
    """
    Test the values of a slider stays matched to the values of the dims point.
    """
    ndim = 4
    view = QtDims(Dims(ndim=ndim))
    qtbot.addWidget(view)

    # Check that values of the dimension slider matches the values of the
    # dims point at initialization
    first_slider = view.slider_widgets[0].slider
    assert first_slider.value() == view.dims.point[0]

    # Check that values of the dimension slider matches the values of the
    # dims point after the point has been moved within the dims
    view.dims.set_point(0, 2)
    assert first_slider.value() == view.dims.point[0]

    # Check that values of the dimension slider matches the values of the
    # dims point after the point has been moved within the slider
    first_slider.setValue(1)
    assert first_slider.value() == view.dims.point[0]


def test_slider_range(qtbot):
    """
    Tests range of the slider is matched to the range of the dims
    """
    ndim = 4
    view = QtDims(Dims(ndim=ndim))
    qtbot.addWidget(view)

    # Check the maximum allowed value of the slider is one less
    # than the allowed nsteps of the dims at initialization
    first_slider = view.slider_widgets[0].slider
    assert first_slider.minimum() == 0
    assert first_slider.maximum() == view.dims.nsteps[0] - 1
    assert first_slider.singleStep() == 1

    # Check the maximum allowed value of the slider stays one less
    # than the allowed nsteps of the dims after updates
    view.dims.set_range(0, (1, 5, 2))
    assert first_slider.minimum() == 0
    assert first_slider.maximum() == view.dims.nsteps[0] - 1
    assert first_slider.singleStep() == 1


def test_singleton_dims(qtbot):
    """
    Test singleton dims causes no slider.
    """
    ndim = 4
    dims = Dims(ndim=ndim)
    dims.set_range(0, (0, 0, 1))
    view = QtDims(dims)
    qtbot.addWidget(view)

    # Check that the dims model has been appended to the dims view
    assert view.dims == dims

    # Check the number of displayed sliders is only one
    assert view.nsliders == 4
    assert np.sum(view._displayed_sliders) == 1
    assert np.all(
        [
            s.isVisibleTo(view) == d
            for s, d in zip(
                view.slider_widgets, view._displayed_sliders, strict=False
            )
        ]
    )

    # Change ndisplay to three
    view.dims.ndisplay = 3

    # Check no sliders now shown
    assert np.sum(view._displayed_sliders) == 0

    # Change ndisplay back to two
    view.dims.ndisplay = 2

    # Check only slider now shown
    assert np.sum(view._displayed_sliders) == 1


def test_order_when_changing_ndim(qtbot):
    """
    Test order of the sliders when changing the number of dimensions.
    """
    ndim = 4
    view = QtDims(Dims(ndim=ndim))
    qtbot.addWidget(view)

    # Check that values of the dimension slider matches the values of the
    # dims point after the point has been moved within the dims
    view.dims.set_point(0, 2)
    view.dims.set_point(1, 1)
    for i in range(view.dims.ndim - 2):
        slider = view.slider_widgets[i].slider
        assert slider.value() == view.dims.point[i]

    # Check the matching dimensions and sliders are preserved when
    # dimensions are added
    view.dims.ndim = 5
    for i in range(view.dims.ndim - 2):
        slider = view.slider_widgets[i].slider
        assert slider.value() == view.dims.point[i]

    # Check the matching dimensions and sliders are preserved when dims
    # dimensions are removed
    view.dims.ndim = 4
    for i in range(view.dims.ndim - 2):
        slider = view.slider_widgets[i].slider
        assert slider.value() == view.dims.point[i]

    # Check the matching dimensions and sliders are preserved when dims
    # dimensions are removed
    view.dims.ndim = 3
    for i in range(view.dims.ndim - 2):
        slider = view.slider_widgets[i].slider
        assert slider.value() == view.dims.point[i]


def test_update_dims_labels(qtbot):
    """
    Test that the slider_widget axis labels are updated with the dims model
    and vice versa with eliding capabilites.
    """
    ndim = 4
    view = QtDims(Dims(ndim=ndim))
    qtbot.addWidget(view)

    # set initial widget width and show it to be able to trigger `resizeEvent`
    view.setFixedWidth(100)
    view.show()

    view.dims.axis_labels = list('TZYX')
    assert [w.axis_label.text() for w in view.slider_widgets] == list('TZYX')

    observed_axis_labels_event = False

    def on_axis_labels_changed():
        nonlocal observed_axis_labels_event
        observed_axis_labels_event = True

    view.dims.events.axis_labels.connect(on_axis_labels_changed)
    first_label = view.slider_widgets[0].axis_label
    assert first_label.text() == view.dims.axis_labels[0]

    # check that the label text corresponds with the dims model
    # while being elided on the GUI
    first_label.setFocus()
    first_label.selectAll()
    qtbot.keyClicks(first_label, 'napari')
    assert first_label.text() == view.dims.axis_labels[0]
    assert '…' in first_label._elidedText()
    assert observed_axis_labels_event

    # increase width to check the full text is shown
    view.setFixedWidth(250)
    assert first_label.text() == view.dims.axis_labels[0]
    assert first_label._elidedText() == view.dims.axis_labels[0]


def test_slice_labels_scale_with_font_size(qtbot):
    """Slice labels get wider when the font size increases."""
    view = QtDims(Dims(ndim=3))
    qtbot.addWidget(view)
    slice_label = view.slider_widgets[0].totslice_label
    original_width = slice_label.width()

    view.setStyleSheet(
        get_stylesheet('dark', extra_variables={'font_size': '20pt'})
    )
    view._on_font_changed()

    assert slice_label.width() > original_width


def test_model_axis_label_updates_do_not_write_back(qtbot):
    """Programmatic model updates should not re-enter through QLineEdit signals."""
    dims = Dims(ndim=4)
    view = QtDims(dims)
    qtbot.addWidget(view)

    calls = []
    original = Dims.set_axis_label

    def wrapped(self, axis, label):
        calls.append((axis, label))
        return original(self, axis, label)

    with patch.object(Dims, 'set_axis_label', wrapped):
        dims.axis_labels = ('T', 'Z', 'Y', 'X')

    assert dims.axis_labels == ('T', 'Z', 'Y', 'X')
    assert [widget.axis_label.text() for widget in view.slider_widgets] == [
        'T',
        'Z',
        'Y',
        'X',
    ]
    assert calls == []


def test_slider_press_updates_last_used(qtbot):
    """pressing on the slider should update the dims.last_used property"""
    ndim = 5
    view = QtDims(Dims(ndim=ndim))
    qtbot.addWidget(view)

    for i, widg in enumerate(view.slider_widgets):
        widg.slider.sliderPressed.emit()
        if i in [0, 1, 2]:
            # only the first three dims should have visible sliders
            assert widg.isVisibleTo(view)
            assert view.dims.last_used == i
        else:
            # sliders should not be visible for the following dims and the
            # last_used should fallback to the first available dim with a
            # visible slider (dim 0)
            assert not widg.isVisibleTo(view)
            assert view.dims.last_used == 0


def test_last_used_style_property_set_at_creation(qtbot):
    """The active slider is marked from the start, not only after a change.

    The ``last_used`` event only fires on a change, so with the default
    ``last_used == 0`` freshly created sliders never got the style property
    and the active slider opened unhighlighted.
    """
    view = QtDims(Dims(ndim=4))
    qtbot.addWidget(view)

    assert view.dims.last_used == 0
    assert [
        widg.slider.property('last_used') for widg in view.slider_widgets
    ] == [True, False, False, False]

    view.dims.last_used = 1
    assert [
        widg.slider.property('last_used') for widg in view.slider_widgets
    ] == [False, True, False, False]


@pytest.mark.disable_qtimer_start
def test_refused_slider_and_slice_edits_snap_back(qtbot):
    dims = Dims(ndim=3, range=((0, 10, 1),) * 3)
    view = QtDims(dims)
    qtbot.addWidget(view)
    row = view.slider_widgets[0]
    dims.lock_axis(0)

    row.slider.setValue(5)
    assert row.slider.value() == 0

    row.curslice_label.setText('7')
    row.curslice_label.editingFinished.emit()
    assert row.curslice_label.text() == '0'


def test_frame_request_that_moves_nothing_keeps_playback_armed(qtbot):
    dims = Dims(ndim=3, range=((0, 10, 1),) * 3)
    view = QtDims(dims)
    qtbot.addWidget(view)

    dims._play_ready = True
    view._set_frame(0, dims.current_step[0])

    assert dims._play_ready


def test_lock_button_toggles_the_axis_lock(qt_dims, qtbot):
    qt_dims.dims.ndim = 3
    slider = qt_dims.slider_widgets[0]

    qtbot.mouseClick(slider.lock_button, Qt.MouseButton.LeftButton)
    assert qt_dims.dims.is_axis_locked(0)

    qtbot.mouseClick(slider.lock_button, Qt.MouseButton.LeftButton)
    assert not qt_dims.dims.is_axis_locked(0)


def test_locked_axis_disables_its_navigation_controls(qt_dims):
    qt_dims.dims.ndim = 3
    slider = qt_dims.slider_widgets[0]

    qt_dims.dims.lock_axis(0)

    assert not slider.slider.isEnabled()
    assert not slider.play_button.isEnabled()
    assert not slider.curslice_label.isEnabled()
    # the padlock has to stay clickable or the lock cannot be released
    assert slider.lock_button.isEnabled()

    qt_dims.dims.unlock_axis(0)
    assert slider.slider.isEnabled()


@pytest.mark.disable_qtimer_start
def test_refused_navigation_flashes_the_padlock(qt_dims):
    qt_dims.dims.ndim = 3
    qt_dims.dims.set_range(0, (0, 5, 1))
    slider = qt_dims.slider_widgets[0]
    qt_dims.dims.lock_axis(0)
    assert not slider.lock_button.property('flash')

    with pytest.raises(AxisLockedError):
        qt_dims.dims.set_point(0, 3)

    assert slider.lock_button.property('flash')


def _press(widget):
    """Send a press straight to ``widget``, as a real click on it would."""
    centre = widget.rect().center()
    QApplication.sendEvent(
        widget,
        QMouseEvent(
            QEvent.Type.MouseButtonPress,
            QPointF(centre),
            QPointF(widget.mapToGlobal(centre)),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        ),
    )


@pytest.mark.parametrize(
    'control', ['slider', 'play_button', 'curslice_label']
)
@pytest.mark.disable_qtimer_start
def test_pressing_a_frozen_control_flashes_the_padlock(qt_dims, control):
    qt_dims.dims.ndim = 3
    qt_dims.dims.set_range(0, (0, 5, 1))
    slider_widget = qt_dims.slider_widgets[0]
    qt_dims.dims.lock_axis(0)
    assert not slider_widget.lock_button.property('flash')

    _press(getattr(slider_widget, control))

    assert slider_widget.lock_button.property('flash')


@pytest.mark.disable_qtimer_start
def test_pressing_a_frozen_slider_claims_the_axis(qt_dims):
    qt_dims.dims.ndim = 3
    qt_dims.dims.set_range(0, (0, 5, 1))
    qt_dims.dims.last_used = 1
    slider_widget = qt_dims.slider_widgets[0]
    qt_dims.dims.lock_axis(0)

    _press(slider_widget.slider)

    assert qt_dims.dims.last_used == 0


def test_locking_a_playing_axis_stops_it(qt_dims, qtbot):
    qt_dims.dims.ndim = 3
    qt_dims.dims.set_range(0, (0, 5, 1))

    with qtbot.waitSignal(qt_dims._animation_thread.started):
        qt_dims.play(0, fps=20)
    qtbot.waitUntil(lambda: qt_dims.is_playing)

    with qtbot.waitSignal(qt_dims._animation_thread.finished):
        qt_dims.dims.lock_axis(0)

    assert not qt_dims.is_playing


def test_locked_axis_does_not_start_playing(qt_dims):
    qt_dims.dims.ndim = 3
    qt_dims.dims.set_range(0, (0, 5, 1))
    qt_dims.dims.lock_axis(0)

    qt_dims.play(0)

    assert not qt_dims.is_playing


@pytest.mark.skipif(
    os.environ.get('CI') and platform == 'win32',
    reason='not working in windows VM',
)
def test_play_button(qtbot, mock_qt_method_ctx, qt_dims):
    """test that the play button and its popup dialog work"""
    ndim = 3
    qt_dims.dims.ndim = ndim
    qtbot.addWidget(qt_dims)
    slider = qt_dims.slider_widgets[0]
    button = slider.play_button

    # Need looping playback so that it does not stop before we can assert that.
    assert slider.loop_mode == 'loop'
    assert not qt_dims.is_playing

    # `is_playing` changes in the animation thread, while the button only
    # learns about it from the queued `started`/`finished` signals. Wait for
    # both, otherwise the second click starts playback again instead of
    # stopping it.
    qtbot.mouseClick(button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(
        lambda: qt_dims.is_playing and button.property('playing') == 'True'
    )

    qtbot.mouseClick(button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(
        lambda: (
            not qt_dims.is_playing and button.property('playing') == 'False'
        )
    )

    with mock_qt_method_ctx(button.popup, 'show_above_mouse') as mock_popup:
        qtbot.mouseClick(button, Qt.MouseButton.RightButton)
        mock_popup.assert_called_once()

    # Check popup updates widget properties (fps, play mode and loop mode)
    button.fpsspin.clear()
    qtbot.keyClicks(button.fpsspin, '11')
    qtbot.keyClick(button.fpsspin, Qt.Key.Key_Enter)
    assert slider.fps == button.fpsspin.value() == 11
    button.reverse_check.setChecked(True)
    assert slider.fps == -button.fpsspin.value() == -11
    button.mode_combo.setCurrentText('once')
    assert slider.loop_mode == button.mode_combo.currentText() == 'once'
    qtbot.waitUntil(qt_dims._animation_thread.isFinished)


def test_play_popup_stays_open_on_enter(qtbot, qt_dims):
    qt_dims.dims.ndim = 3
    qtbot.addWidget(qt_dims)
    slider = qt_dims.slider_widgets[0]
    button = slider.play_button

    button.popup.show()
    qtbot.waitUntil(button.popup.isVisible)

    button.fpsspin.setFocus()
    button.fpsspin.clear()
    qtbot.keyClicks(button.fpsspin, '11')
    qtbot.keyClick(button.fpsspin, Qt.Key.Key_Enter)

    assert slider.fps == button.fpsspin.value() == 11
    assert button.popup.isVisible()

    # the spinbox used to clear focus, so a second press reached the popup
    focused = button.popup.focusWidget() or button.popup
    qtbot.keyClick(focused, Qt.Key.Key_Enter)
    assert button.popup.isVisible()


def test_loop_mode_model_update_emits_once(qtbot):
    dims = Dims(ndim=3)
    view = QtDims(dims)
    qtbot.addWidget(view)
    slider = view.slider_widgets[0]

    observed = []
    slider.mode_changed.connect(observed.append)

    slider.loop_mode = 'once'

    assert slider.loop_mode == 'once'
    assert slider.play_button.mode_combo.currentText() == 'once'
    assert observed == ['once']
