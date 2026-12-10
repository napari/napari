import numpy as np

from napari._qt.layer_controls.qt_shapes_controls import QtShapesControls
from napari.layers import Shapes
from napari.utils.colormaps.standardize_color import transform_color

_SHAPES = np.random.random((10, 4, 2))


def test_shape_controls_face_color(qtbot):
    """Check updating of face color updates QtShapesControls."""
    layer = Shapes(_SHAPES)
    qtctrl = QtShapesControls(layer)
    qtbot.addWidget(qtctrl)
    target_color = transform_color(layer.current_face_color)[0]
    np.testing.assert_almost_equal(
        qtctrl._style_control.channel_widgets['face_color'].color_edit.color,
        target_color,
    )

    # Update current face color
    layer.current_face_color = 'red'
    target_color = transform_color(layer.current_face_color)[0]
    np.testing.assert_almost_equal(
        qtctrl._style_control.channel_widgets['face_color'].color_edit.color,
        target_color,
    )


def test_shape_controls_border_color(qtbot):
    """Check updating of border color updates QtShapesControls."""
    layer = Shapes(_SHAPES)
    qtctrl = QtShapesControls(layer)
    qtbot.addWidget(qtctrl)
    target_color = transform_color(layer.current_border_color)[0]
    np.testing.assert_almost_equal(
        qtctrl._style_control.channel_widgets['border_color'].color_edit.color,
        target_color,
    )

    # Update current border color
    layer.current_border_color = 'red'
    target_color = transform_color(layer.current_border_color)[0]
    np.testing.assert_almost_equal(
        qtctrl._style_control.channel_widgets['border_color'].color_edit.color,
        target_color,
    )


def test_text_visible_checkbox(qtbot):
    layer = Shapes(_SHAPES)
    qtctrl = QtShapesControls(layer)
    qtbot.addWidget(qtctrl)
    qtctrl._text_visibility_control.text_disp_checkbox.setChecked(True)
    assert layer.text.visible
    qtctrl._text_visibility_control.text_disp_checkbox.setChecked(False)
    assert not layer.text.visible
    qtctrl._text_visibility_control.text_disp_checkbox.setChecked(True)
    assert layer.text.visible


def test_text_scaling_checkbox(qtbot):
    layer = Shapes(_SHAPES)
    qtctrl = QtShapesControls(layer)
    qtbot.addWidget(qtctrl)
    assert not layer.text.scaling
    qtctrl._text_visibility_control.text_scaling_checkbox.setChecked(True)
    assert layer.text.scaling
    qtctrl._text_visibility_control.text_scaling_checkbox.setChecked(False)
    assert not layer.text.scaling
