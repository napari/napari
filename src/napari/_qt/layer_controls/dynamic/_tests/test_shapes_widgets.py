from __future__ import annotations

from typing import TYPE_CHECKING

from napari._qt.layer_controls.dynamic.widgets._shapes import (
    QtEdgeWidthSliderControl,
)
from napari.layers import Shapes

if TYPE_CHECKING:
    from napari._qt.layer_controls.dynamic._tests.conftest import QtWrap


class TestQtEdgeWidthSliderControl:
    def test_init(self, qt_wrap: QtWrap):
        shapes = Shapes()
        control = QtEdgeWidthSliderControl([shapes])
        qt_wrap.add_control(control)

    def test_edge_width(self, qt_wrap: QtWrap):
        shapes = Shapes()
        control = QtEdgeWidthSliderControl([shapes])
        qt_wrap.add_control(control)

        assert shapes.current_edge_width == 1.0
        assert control.edge_width_slider.value() == 1

        shapes.current_edge_width = 5.0
        assert control.edge_width_slider.value() == 5

        control.edge_width_slider.setValue(10)
        assert shapes.current_edge_width == 10.0
