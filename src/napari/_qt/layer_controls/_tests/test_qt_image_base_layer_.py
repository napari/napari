import os

import numpy as np
import pytest
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QApplication, QColorDialog, QPushButton

from napari._qt.layer_controls.qt_image_controls_base import (
    QtBaseImageControls,
    QtLayerControls,
)
from napari._qt.layer_controls.widgets.qt_contrast_limits import (
    QContrastLimitsPopup,
    range_to_decimals,
)
from napari.components.dims import Dims
from napari.layers import Image, Surface

_IMAGE = np.arange(100).astype(np.uint16).reshape((10, 10))
_SURF = (
    np.random.random((10, 2)),
    np.random.randint(10, size=(6, 3)),
    np.arange(100).astype(float),
)


@pytest.mark.parametrize('layer', [Image(_IMAGE), Surface(_SURF)])
def test_base_controls_creation(qtbot, layer):
    """Check basic creation of QtBaseImageControls works"""
    qtctrl = QtBaseImageControls(layer)
    qtbot.addWidget(qtctrl)
    original_clims = tuple(layer.contrast_limits)
    slider_clims = (
        qtctrl._contrast_limits_control.contrast_limits_slider.value()
    )
    assert slider_clims[0] == 0
    assert slider_clims[1] == 99
    assert tuple(slider_clims) == original_clims


@pytest.mark.parametrize('layer', [Image(_IMAGE), Surface(_SURF)])
def test_clim_right_click_shows_popup(qtbot, layer, monkeypatch):
    """Right clicking on the contrast limits slider should show a popup."""
    # Suppress the actual window with a plain recorder function rather than a
    # Mock.  QContrastLimitsPopup connects a signal to one of its own bound
    # methods in __init__, so opening the popup makes PySide6 build the class
    # metaobject (parsePythonType), which walks the class __dict__.  A Mock
    # left there by patch.object crashes that walk (segfault on
    # PySide6 6.10 / Python 3.14); a plain function is introspected safely.
    show_calls = []
    monkeypatch.setattr(
        QContrastLimitsPopup, 'show', lambda self: show_calls.append(self)
    )
    qtctrl = QtBaseImageControls(layer)
    qtbot.addWidget(qtctrl)
    qtbot.mousePress(
        qtctrl._contrast_limits_control.contrast_limits_slider,
        Qt.MouseButton.RightButton,
    )
    assert hasattr(qtctrl._contrast_limits_control, 'clim_popup')
    # this mock doesn't seem to be working on cirrus windows
    # but it works on local windows tests...
    if not (os.name == 'nt' and os.getenv('CI')):
        assert len(show_calls) == 1


@pytest.mark.parametrize('layer', [Image(_IMAGE), Surface(_SURF)])
def test_changing_model_updates_view(qtbot, layer):
    """Changing the model attribute should update the view"""
    qtctrl = QtBaseImageControls(layer)
    qtbot.addWidget(qtctrl)
    new_clims = (20, 40)
    layer.contrast_limits = new_clims
    assert (
        tuple(qtctrl._contrast_limits_control.contrast_limits_slider.value())
        == new_clims
    )


@pytest.mark.parametrize(
    'layer', [Image(_IMAGE), Image(_IMAGE.astype(np.int32)), Surface(_SURF)]
)
def test_range_popup_clim_buttons(qtbot, qapp, layer, monkeypatch):
    """The buttons in the clim_popup should adjust the contrast limits value"""
    # Plain no-op function instead of a Mock: a Mock in the popup class
    # __dict__ segfaults PySide6's metaobject introspection (see
    # test_clim_right_click_shows_popup).
    monkeypatch.setattr(QContrastLimitsPopup, 'show', lambda self: None)
    # this test relies implicitly on ndisplay=3 which is now a broken assumption?
    layer._slice_dims(Dims(ndim=3, ndisplay=3))
    qtctrl = QtBaseImageControls(layer)
    qtbot.addWidget(qtctrl)
    original_clims = tuple(layer.contrast_limits)
    layer.contrast_limits = (20, 40)
    qtbot.mousePress(
        qtctrl._contrast_limits_control.contrast_limits_slider,
        Qt.MouseButton.RightButton,
    )

    # pressing the reset button returns the clims to the default values
    reset_button = qtctrl._contrast_limits_control.clim_popup.findChild(
        QPushButton, 'reset_clims_button'
    )
    reset_button.click()
    qapp.processEvents()
    assert (
        tuple(qtctrl._contrast_limits_control.contrast_limits_slider.value())
        == original_clims
    )

    rangebtn = qtctrl._contrast_limits_control.clim_popup.findChild(
        QPushButton, 'full_clim_range_button'
    )
    # data in this test is uint16 or int32 for Image, and float for Surface.
    # Surface will not have a "full range button"
    if np.issubdtype(layer.dtype, np.integer):
        info = np.iinfo(layer.dtype)
        rangebtn.click()
        qapp.processEvents()
        assert tuple(layer.contrast_limits_range) == (info.min, info.max)
        min_ = qtctrl._contrast_limits_control.contrast_limits_slider.minimum()
        max_ = qtctrl._contrast_limits_control.contrast_limits_slider.maximum()
        assert (min_, max_) == (info.min, info.max)
    else:
        assert rangebtn is None


def test_range_popup_reset_percentiles(qtbot, qapp, monkeypatch):
    """The reset button uses the percentiles set in the clim_popup."""
    monkeypatch.setattr(QContrastLimitsPopup, 'show', lambda self: None)
    # values 0 to 99 and one outlier
    data = np.arange(101, dtype=float).reshape(1, 101)
    data[0, -1] = 60000
    layer = Image(data)
    qtctrl = QtBaseImageControls(layer)
    qtbot.addWidget(qtctrl)
    control = qtctrl._contrast_limits_control

    control.show_clim_popup()
    popup = control.clim_popup
    reset_button = popup.findChild(QPushButton, 'reset_clims_button')
    # by default, reset uses the minimum and maximum
    assert popup.percentiles == (0, 100)
    reset_button.click()
    qapp.processEvents()
    np.testing.assert_allclose(layer.contrast_limits, (0, 60000))

    # with percentiles, the outlier is ignored
    popup.percentile_low_spinbox.setValue(1)
    popup.percentile_high_spinbox.setValue(99)
    reset_button.click()
    qapp.processEvents()
    np.testing.assert_allclose(layer.contrast_limits, (1, 99))

    # the percentiles are kept when the popup is opened again
    control.show_clim_popup()
    assert control.clim_popup.percentiles == (1, 99)


def test_range_popup_percentiles_stay_ordered(qtbot):
    """The lower percentile cannot go above the upper one."""
    popup = QContrastLimitsPopup(Image(_IMAGE), percentiles=(10, 20))
    qtbot.addWidget(popup)
    popup.percentile_low_spinbox.setValue(50)
    low, high = popup.percentiles
    assert low < high == 20


@pytest.mark.parametrize('mag', list(range(-16, 16, 4)))
def test_clim_slider_step_size_and_precision(qtbot, mag):
    """Make sure the slider has a reasonable step size and precision.

    ...across a broad range of orders of magnitude.
    """
    layer = Image(np.random.rand(20, 20) * 10**mag)
    popup = QContrastLimitsPopup(layer)
    qtbot.addWidget(popup)

    # scale precision with the log of the data range order of magnitude
    # eg.   0 - 1   (0 order of mag)  -> 3 decimal places
    #       0 - 10  (1 order of mag)  -> 2 decimals
    #       0 - 100 (2 orders of mag) -> 1 decimal
    #       ≥ 3 orders of mag -> no decimals
    # no more than 64 decimals
    decimals = range_to_decimals(layer.contrast_limits, layer.dtype)
    assert popup.slider.decimals() == decimals

    # the slider step size should also be inversely proportional to the data
    # range, with 1000 steps across the data range
    assert popup.slider.singleStep() == 10**-decimals


def test_qt_image_controls_change_contrast(qtbot):
    layer = Image(np.random.rand(8, 8))
    qtctrl = QtBaseImageControls(layer)
    qtbot.addWidget(qtctrl)
    qtctrl._contrast_limits_control.contrast_limits_slider.setValue((0.1, 0.8))
    assert tuple(layer.contrast_limits) == (0.1, 0.8)


def test_tensorstore_clim_popup(qtbot):
    """Regression to test, makes sure it works with tensorstore dtype"""
    ts = pytest.importorskip('tensorstore')
    layer = Image(ts.array(np.random.rand(20, 20)))
    qtbot.addWidget(QContrastLimitsPopup(layer))


@pytest.mark.parametrize(
    ('layer', 'supports_histogram'),
    [
        (Image(_IMAGE), True),
        (Image(np.dstack([_IMAGE, _IMAGE, _IMAGE]), rgb=True), True),
        (Surface(_SURF), False),
    ],
)
def test_contrast_limits_popup_histogram_boundary(
    qtbot, layer, supports_histogram
):
    """The contrast popup embeds histogram UI only when the layer type supports it
    AND histogram was enabled before popup creation.  Content is lazy-created
    in _ensure_histogram_content()."""
    if supports_histogram:
        layer.histogram.enabled = True
    popup = QContrastLimitsPopup(layer)
    qtbot.addWidget(popup)

    # Popup has histogram_content only after lazy creation is triggered
    if supports_histogram:
        popup._ensure_histogram_content()
    assert (popup.histogram_content is not None) is supports_histogram
    if supports_histogram:
        assert popup.histogram_content.histogram_widget is not None
        assert popup.histogram_content.settings_widget is not None


def test_blending_opacity_slider(qtbot):
    """Tests whether opacity slider is disabled for minimum, opaque, and multiplicative blending."""
    layer = Image(np.random.rand(8, 8))
    qtctrl = QtLayerControls(layer)
    qtbot.addWidget(qtctrl)
    assert layer.blending == 'translucent'
    # check that the opacity slider is present by default
    assert qtctrl._opacity_blending_controls.opacity_slider.isEnabled()
    # set minimum blending, the opacity slider should be disabled
    layer.blending = 'minimum'
    assert not qtctrl._opacity_blending_controls.opacity_slider.isEnabled()
    # set the blending to 'additive' confirm the slider is enabled
    layer.blending = 'additive'
    assert layer.blending == 'additive'
    assert qtctrl._opacity_blending_controls.opacity_slider.isEnabled()
    # set opaque blending, the opacity slider should be disabled
    layer.blending = 'opaque'
    assert layer.blending == 'opaque'
    assert not qtctrl._opacity_blending_controls.opacity_slider.isEnabled()
    # set the blending back to 'translucent' confirm the slider is enabled
    layer.blending = 'translucent'
    assert layer.blending == 'translucent'
    assert qtctrl._opacity_blending_controls.opacity_slider.isEnabled()
    # set multiplicative blending, the opacity slider should be disabled
    layer.blending = 'multiplicative'
    assert layer.blending == 'multiplicative'
    assert not qtctrl._opacity_blending_controls.opacity_slider.isEnabled()
    # set the blending back to 'additive' confirm the slider is enabled
    layer.blending = 'additive'
    assert layer.blending == 'additive'
    assert qtctrl._opacity_blending_controls.opacity_slider.isEnabled()


@pytest.mark.parametrize('layer', [Image(_IMAGE), Surface(_SURF)])
def test_custom_colormap(qtbot, layer):
    """Test whether colormap button does anything."""
    qtctrl = QtBaseImageControls(layer)

    # check widget popup
    assert isinstance(qtctrl._colormap_control.colorbar_label, QPushButton), (
        'Colorbar button not found'
    )
    qtbot.mouseRelease(
        qtctrl._colormap_control.colorbar_label, Qt.MouseButton.LeftButton
    )
    # close still open popup widgets
    for widget in QApplication.topLevelWidgets():
        if isinstance(widget, QColorDialog):
            widget.close()
