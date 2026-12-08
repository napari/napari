from __future__ import annotations

from typing import TYPE_CHECKING

from qtpy.QtCore import Signal
from qtpy.QtWidgets import QHBoxLayout, QWidget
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
    or of the whole catalog of the cmap package (with "Add Colormap...").

    Parameters
    ----------
    parent : qtpy.QtWidgets.QWidget, optional
        The parent widget.

    Attributes
    ----------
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
        # the combobox holds cmap colormaps, made from napari colormaps or
        # picked from the cmap catalog: these map one to the other by name
        self._napari_colormaps: dict[str, Colormap] = {}
        self._cmap_colormaps: dict[str, cmap.Colormap] = {}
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
            [self._add(cm) for cm in AVAILABLE_COLORMAPS.values()]
        )
        self.colormap_combobox.currentColormapChanged.connect(
            self._on_colormap_change
        )

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.colormap_combobox)

    def _add(
        self, colormap: Colormap, cmap_colormap: cmap.Colormap | None = None
    ) -> cmap.Colormap:
        """Keep track of a napari colormap and its cmap equivalent."""
        if cmap_colormap is None:
            cmap_colormap = _napari_colormap_to_cmap(colormap)
        self._napari_colormaps[cmap_colormap.name] = colormap
        self._cmap_colormaps[colormap.name] = cmap_colormap
        return cmap_colormap

    def setColormap(self, colormap: Colormap) -> None:
        """Show the given colormap, without emitting ``colormap_changed``.

        Colormaps that are not in the dropdown yet are added to it.
        """
        cmap_colormap = self._cmap_colormaps.get(colormap.name)
        if cmap_colormap is None:
            cmap_colormap = self._add(colormap)
        # not blocking signals, so the combobox keeps its own state in sync
        self._setting_colormap = True
        try:
            self.colormap_combobox.setCurrentColormap(cmap_colormap)
        finally:
            self._setting_colormap = False

    def _on_colormap_change(self, cmap_colormap: cmap.Colormap) -> None:
        if self._setting_colormap:
            return
        colormap = self._napari_colormaps.get(cmap_colormap.name)
        if colormap is None:
            # picked from the catalog of the cmap package
            colormap = ensure_colormap(_cmap_to_napari_colormap(cmap_colormap))
            self._add(colormap, cmap_colormap)
        else:
            # prefer the registered colormap, in case it was replaced
            colormap = AVAILABLE_COLORMAPS.get(colormap.name, colormap)
        self.colormap_changed.emit(colormap)
