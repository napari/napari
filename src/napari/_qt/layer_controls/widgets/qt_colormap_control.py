from qtpy.QtWidgets import QHBoxLayout, QLabel, QWidget

from napari._qt.layer_controls.widgets.qt_widget_controls_base import (
    QtWidgetControlsBase,
    QtWrappedLabel,
)
from napari._qt.widgets.qt_colormap_picker import QtColormapPicker
from napari.layers.base.base import Layer
from napari.utils.colormaps import Colormap


class QtColormapControl(QtWidgetControlsBase):
    """
    Class that wraps the connection of events/signals between the layer colormaps
    attribute and Qt widgets.

    Parameters
    ----------
    parent: qtpy.QtWidgets.QWidget
        An instance of QWidget that will be used as widgets parent
    layer : napari.layers.Layer
        An instance of a napari layer.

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

    def __init__(self, parent: QWidget, layer: Layer) -> None:
        super().__init__(parent, layer)
        # Setup layer
        self._layer.events.colormap.connect(self._on_colormap_change)

        # Setup widgets
        self.colormap_picker = QtColormapPicker(parent)
        self.colormap_picker.colormap_changed.connect(self.change_color)
        self.colormap_combobox = self.colormap_picker.colormap_combobox
        self.colorbar_label = self.colormap_picker.colorbar_label

        colormap_layout = QHBoxLayout()
        colormap_layout.setContentsMargins(0, 0, 0, 2)
        if hasattr(self._layer, 'rgb') and self._layer.rgb:
            colormap_layout.addWidget(QLabel('RGB'))
            self.colormap_picker.setVisible(False)
        else:
            colormap_layout.addWidget(self.colormap_picker, stretch=1)
        self.colormapWidget = QWidget()
        self.colormapWidget.setLayout(colormap_layout)
        self.colormapWidget.setProperty('foreground', 'true')

        self._on_colormap_change()

        self.colormap_widget_label = QtWrappedLabel('colormap:')

    def change_color(self, colormap: Colormap) -> None:
        """Change colormap on the layer model.

        Parameters
        ----------
        colormap : napari.utils.colormaps.Colormap
            The colormap picked in the colormap picker.
        """
        self._layer.colormap = colormap

    def _on_colormap_change(self) -> None:
        """Receive layer model colormap change event and update dropdown menu."""
        self.colormap_picker.setColormap(self._layer.colormap)

    def get_widget_controls(
        self,
    ) -> list[tuple[QtWrappedLabel, QWidget] | tuple[QWidget]]:
        return [(self.colormap_widget_label, self.colormapWidget)]
