from __future__ import annotations

from typing import TYPE_CHECKING

from napari._qt.layer_controls.dynamic.widgets.qt_style_controls import (
    QtStyleControl,
)
from napari._qt.layer_controls.qt_layer_controls_base import QtLayerControls
from napari._qt.layer_controls.widgets import (
    QtProjectionModeControl,
)
from napari._qt.layer_controls.widgets._vectors import (
    QtLengthSpinBoxControl,
    QtVectorStyleComboBoxControl,
    QtWidthSpinBoxControl,
)
from napari.layers.base._base_constants import Mode

if TYPE_CHECKING:
    import napari.layers


class QtVectorsControls(QtLayerControls):
    """Qt view and controls for the napari Vectors layer.

    Parameters
    ----------
    layer : napari.layers.Vectors
        An instance of a napari Vectors layer.

    Attributes
    ----------
    _length_spinbox_control : napari._qt.layer_controls.widgets._vectors.QtLengthSpinBoxControl
        Widget that wraps a spinbox widget controlling length of vectors.
    _projection_mode_control : napari._qt.layer_controls.widgets.QtProjectionModeControl
        Widget that wraps dropdown menu to select the projection mode for the layer.
    _style_control : napari._qt.layer_controls.dynamic.widgets.qt_style_controls.QtStyleControl
        Widget that wraps the widgets controlling the edge color encoding.
    _vector_style_combobox_control : napari._qt.layer_controls.widgets._vectors.QtVectorStyleComboBoxControl
        Widget that wraps a dropdown widget to select vector_style for the vectors.
    _width_spinbox_control : napari._qt.layer_controls.widgets._vectors.QtWidthSpinBoxControl
        Widget that wraps a spinbox controlling edge line width of vectors.
    """

    layer: napari.layers.Vectors
    MODE = Mode
    PAN_ZOOM_ACTION_NAME = 'activate_tracks_pan_zoom_mode'
    TRANSFORM_ACTION_NAME = 'activate_tracks_transform_mode'

    def __init__(self, layer: napari.layers.Vectors) -> None:
        super().__init__(layer)
        # Setup widgets controls
        self._width_spinbox_control = QtWidthSpinBoxControl(self, layer)
        self._add_widget_controls(self._width_spinbox_control)
        self._length_spinbox_control = QtLengthSpinBoxControl(self, layer)
        self._add_widget_controls(self._length_spinbox_control)
        self._projection_mode_control = QtProjectionModeControl(self, layer)
        self._add_widget_controls(self._projection_mode_control)
        self._vector_style_combobox_control = QtVectorStyleComboBoxControl(
            self, layer
        )
        self._add_widget_controls(self._vector_style_combobox_control)
        self._style_control = QtStyleControl(layers=[layer], parent=self)
        self._add_widget_controls(self._style_control)
