from __future__ import annotations

from typing import TYPE_CHECKING, Any

from napari._qt.layer_controls.qt_layer_controls_base import QtLayerControls
from napari._qt.widgets.qt_mode_buttons import QtModeRadioButton

if TYPE_CHECKING:
    from napari.layers._graph._graph import _Graph
    from napari.layers.base import Layer
    from napari.utils.misc import StringEnum


class _QtGraphControls(QtLayerControls):
    layer: _Graph

    def __init__(self, layer: _Graph) -> None:
        super().__init__(layer)
        self.transform_button.hide()

    def _radio_button(
        self,
        layer: Layer,
        btn_name: str,
        mode: StringEnum,
        edit_button: bool,
        action_name: str,
        extra_tooltip_text: str = '',
        **kwargs: Any,
    ) -> QtModeRadioButton:
        button = QtModeRadioButton(layer, btn_name, mode, **kwargs)
        self._MODE_BUTTONS[mode] = button
        self.button_group.addButton(button)
        if edit_button:
            self._EDIT_BUTTONS += (button,)
        return button
