"""Reusable histogram content widget for histogram hosts."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from qtpy.QtWidgets import QVBoxLayout, QWidget

from napari._qt.widgets.qt_histogram_canvas import QtHistogramCanvasWidget
from napari._qt.widgets.qt_histogram_settings import QtHistogramSettingsWidget
from napari.settings import get_settings
from napari.utils.events import disconnect_events
from napari.utils.histogram import _make_empty, get_cached_histogram
from napari.utils.theme import Theme, get_theme

if TYPE_CHECKING:
    from qtpy.QtGui import QShowEvent

    from napari.layers import Image, Surface
    from napari.utils.events import Event


class QtHistogramWidget(QWidget):
    """Shared histogram visualization and settings content.

    Only displays the histogram: it shows the results published by the
    ``updated`` and ``completed`` events of ``layer.histogram`` and never
    starts a computation, so any number of widgets can show the same layer.

    Parameters
    ----------
    layer : Image or Surface
        The napari layer to visualize.
    parent : QWidget, optional
        Parent widget.

    Attributes
    ----------
    histogram_canvas : QtHistogramCanvasWidget
        The histogram visualization widget.
    settings_widget : QtHistogramSettingsWidget
        Widget for mode and log scale controls.
    """

    def __init__(
        self,
        layer: Image | Surface,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.layer = layer
        self.bin_edges, self.counts = _make_empty().values()
        self._constructed = False
        self._constructing_content = False
        self.theme = get_theme(get_settings().appearance.theme)

        cached = get_cached_histogram(self.layer)
        if cached is not None:
            self.bin_edges = np.array(cached[0])
            self.counts = np.array(cached[1])

        self.layer.histogram.events.updated.connect(self._on_histogram)
        self.layer.histogram.events.completed.connect(self._on_histogram)
        self.layer.events.colormap.connect(self._on_colormap_change)
        self.layer.events.contrast_limits.connect(self.update_histogram)
        self.layer.events.gamma.connect(self.update_histogram)

    def _ensure_histogram_content(self) -> None:
        """Lazily create the histogram content widget (vispy canvas).

        Sometimes necessary because opengl requires a preexisting context.
        Also, reparenting the native canvas widget can double re-trigger showEvent
        on an already-visible widget, so guard against that.
        """
        if self._constructed or self._constructing_content:
            return
        self._constructing_content = True

        try:
            layout = self._build_histogram_content_layout()
            self.setLayout(layout)
            self._constructed = True
        finally:
            self._constructing_content = False

    def _build_histogram_content_layout(self) -> QVBoxLayout:
        layout = QVBoxLayout()
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)
        self.histogram_canvas = QtHistogramCanvasWidget(
            parent=self,
        )
        self.histogram_canvas._on_theme_change(self.theme)
        layout.addWidget(self.histogram_canvas)
        self.histogram_canvas.update_colormap(self.layer.colormap)

        self.settings_widget = QtHistogramSettingsWidget(
            self.layer.histogram,
            parent=self,
        )
        layout.addWidget(self.settings_widget)
        return layout

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self._ensure_histogram_content()
        self.update_histogram()

    def _on_histogram(self, event: Event) -> None:
        self.bin_edges = event.bin_edges
        self.counts = event.counts
        self.update_histogram()

    def _on_colormap_change(self) -> None:
        if self._constructed:
            self.histogram_canvas.update_colormap(self.layer.colormap)

    def _on_theme_change(self, theme: Theme) -> None:
        self.theme = theme
        if self._constructed:
            self.histogram_canvas._on_theme_change(theme)

    def update_histogram(self) -> None:
        if self._constructed:
            self.histogram_canvas.histogram_visual.set_data(
                bin_edges=self.bin_edges,
                counts=self.counts,
                gamma=self.layer.gamma,
                clims=self.layer.contrast_limits,
                data_range=self.layer.contrast_limits_range,
            )
            self.histogram_canvas.canvas.update()

    def disconnect_widget_controls(self) -> None:
        """Disconnect from the layer."""
        disconnect_events(self.layer.histogram.events, self)
        disconnect_events(self.layer.events, self)

    def cleanup(self) -> None:
        """Disconnect event handlers and clean up child widgets."""
        self.disconnect_widget_controls()
        if self._constructed:
            self.settings_widget.cleanup()
            self.histogram_canvas.cleanup()
