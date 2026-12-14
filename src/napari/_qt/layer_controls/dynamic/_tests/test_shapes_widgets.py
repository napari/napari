from __future__ import annotations

from typing import TYPE_CHECKING

from napari._qt.layer_controls.dynamic.widgets._shapes import (
    QtBorderWidthSliderControl,
)
from napari.layers import Shapes

if TYPE_CHECKING:
    from napari._qt.layer_controls.dynamic._tests.conftest import QtWrap


class TestQtBorderWidthSliderControl:
    def test_init(self, qt_wrap: QtWrap):
        shapes = Shapes()
        control = QtBorderWidthSliderControl([shapes])
        qt_wrap.add_control(control)

    def test_border_width(self, qt_wrap: QtWrap):
        shapes = Shapes()
        control = QtBorderWidthSliderControl([shapes])
        qt_wrap.add_control(control)

        assert shapes.current_border_width == 1.0
        assert control.border_width_slider.value() == 1

        shapes.current_border_width = 5.0
        assert control.border_width_slider.value() == 5

        control.border_width_slider.setValue(10)
        assert shapes.current_border_width == 10.0
