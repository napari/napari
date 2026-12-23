from __future__ import annotations

from typing import TYPE_CHECKING

from qtpy.QtCore import Signal
from qtpy.QtGui import QIcon, QImage, QPixmap
from qtpy.QtWidgets import QHBoxLayout, QPushButton, QWidget
from superqt.cmap import QColormapComboBox

from napari.utils.colormaps import (
    AVAILABLE_COLORMAPS,
    Colormap,
    ensure_colormap,
)
from napari.utils.colormaps.colormap_utils import (
    _cmap_to_napari_colormap,
    _napari_colormap_to_cmap,
)

if TYPE_CHECKING:
    import cmap


class QtColormapPicker(QWidget):
    """Picks a colormap from a searchable dropdown of the available colormaps,
    or of the whole catalog of the cmap package (with "Add Colormap..."), or
    makes one from a color by clicking on the colorbar.

    Parameters
    ----------
    parent : qtpy.QtWidgets.QWidget, optional
        The parent widget.

    Attributes
    ----------
    colorbar_label : qtpy.QtWidgets.QPushButton
        Button showing the colorbar, which makes a colormap from a color.
    colormap_combobox : superqt.cmap.QColormapComboBox
        ComboBox selecting one of the colormaps, which it shows.

    Signals
    -------
    colormap_changed : napari.utils.colormaps.Colormap
        Emitted when a colormap is picked, but not when it is set with
        ``setColormap``.
    """

    colormap_changed = Signal(Colormap)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._setting_colormap = False

        self.colormap_combobox = QColormapComboBox(
            self, allow_user_colormaps=True
        )
        self.colormap_combobox.setObjectName('colormapComboBox')
        # the popup of the search completer is a window without a parent,
        # so it would outlive the picker unless it is parented to it
        if (completer := self.colormap_combobox.completer()) and (
            popup := completer.popup()
        ):
            popup.setParent(self, popup.windowFlags())
        self.colormap_combobox.addColormaps(
            [
                _napari_colormap_to_cmap(cm)
                for cm in AVAILABLE_COLORMAPS.values()
            ]
        )
        self.colormap_combobox.currentColormapChanged.connect(
            self._on_colormap_change
        )

        self.colorbar_label = QPushButton(parent=self)
        self.colorbar_label.setObjectName('colorbar')
        self.colorbar_label.setToolTip(
            'Colorbar: click to make a colormap from a color'
        )
        self.colorbar_label.clicked.connect(self._on_make_colormap)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.colorbar_label)
        layout.addWidget(self.colormap_combobox, stretch=1)

    def setColormap(self, colormap: Colormap) -> None:
        """Show the given colormap, without emitting ``colormap_changed``.

        Colormaps that are not in the dropdown yet are added to it.
        """
        # not blocking signals, so the combobox keeps its own state in sync
        self._setting_colormap = True
        try:
            self.colormap_combobox.setCurrentColormap(
                _napari_colormap_to_cmap(colormap)
            )
        finally:
            self._setting_colormap = False
        self._update_colorbar(colormap)

    def _update_colorbar(self, colormap: Colormap) -> None:
        # Note that QImage expects the image width followed by height
        cbar = colormap.colorbar
        # QImage does not copy the data, so keep a reference while it is used
        data = cbar.tobytes()
        image = QImage(
            data,
            cbar.shape[1],
            cbar.shape[0],
            QImage.Format.Format_RGBA8888,
        )
        self.colorbar_label.setIcon(QIcon(QPixmap.fromImage(image)))

    def _pick(self, colormap: Colormap) -> None:
        self._update_colorbar(colormap)
        self.colormap_changed.emit(colormap)

    def _on_colormap_change(self, cmap_colormap: cmap.Colormap) -> None:
        if self._setting_colormap:
            return
        # napari colormaps get back to themselves, while new ones (e.g. from
        # the cmap catalog) are registered
        self._pick(ensure_colormap(_cmap_to_napari_colormap(cmap_colormap)))

    def _on_make_colormap(self) -> None:
        """Make a new colormap from a color, picked in a dialog."""
        from napari._qt.utils import get_color

        color = get_color(parent=self.colorbar_label, mode='hex')
        if color:
            colormap = ensure_colormap(color)
            # also show it in the dropdown
            self.setColormap(colormap)
            self._pick(colormap)
