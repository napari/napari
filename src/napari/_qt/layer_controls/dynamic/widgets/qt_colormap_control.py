from __future__ import annotations

from typing import TYPE_CHECKING

from qtpy.QtWidgets import QHBoxLayout, QLabel, QWidget

from napari._qt.layer_controls.dynamic.widgets.qt_widget_controls_base import (
    QtWidgetControlsBase,
    QtWrappedLabel,
)
from napari._qt.widgets.qt_colormap_picker import QtColormapPicker

if TYPE_CHECKING:
    from napari.layers import Image, Surface
    from napari.utils.colormaps import Colormap


class QtColormapControl(QtWidgetControlsBase):
    """
    Class that wraps the connection of events/signals between the layer colormaps
    attribute and Qt widgets.

    Parameters
    ----------
    parent: qtpy.QtWidgets.QWidget
        An instance of QWidget that will be used as widgets parent
    layers : list[napari.layers.Image | napari.layers.Surface]
        A list of napari Image and Surface layers.

    Attributes
    ----------
    colorbar_label : qtpy.QtWidgets.QPushButton
        Button showing colorbar widget. Also enables selection of custom colormap.
    colormap_combobox : superqt.cmap.QColormapComboBox
        ComboBox controlling current colormap of the layer.
    colormap_picker : napari._qt.widgets.qt_colormap_picker.QtColormapPicker
        Widget wrapping colorbar_label and colormap_combobox.
    colormapWidget : qtpy.QtWidgets.QWidget
        Widget to wrap combobox and label widgets related with the layer colormap attribute.
    colormap_widget_label : napari._qt.layer_controls.widgets.qt_widget_controls_base.QtWrappedLabel
        Label for the color mode chooser widget.
    """

    _layers: list[Image | Surface]

    def __init__(
        self, layers: list[Image | Surface], parent: QWidget | None = None
    ) -> None:
        super().__init__(layers, parent)
        # Setup layer
        for layer in self._layers:
            layer.events.colormap.connect(self._on_colormap_change)

        # Setup widgets
        self.colormap_picker = QtColormapPicker(parent)
        self.colormap_picker.colormap_changed.connect(self.change_color)
        self.colormap_combobox = self.colormap_picker.colormap_combobox
        self.colorbar_label = self.colormap_picker.colorbar_label

        colormap_layout = QHBoxLayout()
        colormap_layout.setContentsMargins(0, 0, 0, 2)
        if any(hasattr(layer, 'rgb') and layer.rgb for layer in self._layers):
            colormap_layout.addWidget(QLabel('RGB'))
            self.colormap_picker.setVisible(False)

        # we always need to add the colormap picker to the layout,
        # even if it is hidden, to allow proper cleanup on close
        colormap_layout.addWidget(self.colormap_picker, stretch=1)

        self.colormapWidget = QWidget()
        self.colormapWidget.setLayout(colormap_layout)
        self.colormapWidget.setProperty('foreground', 'true')

        self._on_colormap_change()

        self.colormap_widget_label = QtWrappedLabel('colormap:')

    def change_color(self, colormap: Colormap):
        """Change colormap on the layer model.

        Parameters
        ----------
        colormap : napari.utils.colormaps.Colormap
            The colormap picked in the colormap picker.
        """
        for layer in self._layers:
            layer.colormap = colormap

    def _on_colormap_change(self):
        """Receive layer model colormap change event and update dropdown menu."""
        self.colormap_picker.setColormap(self._layers[0].colormap)

    def get_widget_controls(
        self,
    ) -> list[tuple[QtWrappedLabel, QWidget] | tuple[QWidget]]:
        return [(self.colormap_widget_label, self.colormapWidget)]
