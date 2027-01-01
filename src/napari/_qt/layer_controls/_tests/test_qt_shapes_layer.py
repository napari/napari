import numpy as np
from superqt import QLabeledDoubleSlider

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
        qtctrl._face_color_control.face_color_edit.color, target_color
    )

    # Update current face color
    layer.current_face_color = 'red'
    target_color = transform_color(layer.current_face_color)[0]
    np.testing.assert_almost_equal(
        qtctrl._face_color_control.face_color_edit.color, target_color
    )


def test_shape_controls_edge_color(qtbot):
    """Check updating of edge color updates QtShapesControls."""
    layer = Shapes(_SHAPES)
    qtctrl = QtShapesControls(layer)
    qtbot.addWidget(qtctrl)
    target_color = transform_color(layer.current_edge_color)[0]
    np.testing.assert_almost_equal(
        qtctrl._edge_color_control.edge_color_edit.color, target_color
    )

    # Update current edge color
    layer.current_edge_color = 'red'
    target_color = transform_color(layer.current_edge_color)[0]
    np.testing.assert_almost_equal(
        qtctrl._edge_color_control.edge_color_edit.color, target_color
    )


def test_shape_controls_edge_width_slider(qtbot):
    """Check that the edge width slider supports float values."""
    layer = Shapes(_SHAPES)
    qtctrl = QtShapesControls(layer)
    qtbot.addWidget(qtctrl)
    slider = qtctrl._edge_width_slider_control.edge_width_slider

    assert isinstance(slider, QLabeledDoubleSlider)
    assert slider.value() == 1.0

    layer.current_edge_width = 2.5
    assert slider.value() == 2.5

    slider.setValue(3.5)
    assert layer.current_edge_width == 3.5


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
