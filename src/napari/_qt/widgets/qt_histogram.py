"""Reusable histogram content widget for histogram hosts."""

from __future__ import annotations

import contextlib
import logging
import threading
import weakref
from typing import TYPE_CHECKING

import numpy as np
from qtpy.QtCore import QObject, Signal
from qtpy.QtWidgets import QVBoxLayout, QWidget

from napari._qt.widgets.qt_histogram_canvas import QtHistogramCanvasWidget
from napari._qt.widgets.qt_histogram_settings import QtHistogramSettingsWidget
from napari.settings import get_settings
from napari.utils.events import disconnect_events
from napari.utils.histogram import (
    _make_empty,
    get_cached_histogram,
    histogram_fingerprint,
    set_cached_histogram,
)
from napari.utils.theme import Theme, get_theme

if TYPE_CHECKING:
    from qtpy.QtGui import QShowEvent

    from napari.layers import Image, Surface
    from napari.utils.events import Event


logger = logging.getLogger(__name__)


class _HistogramWorker(QObject):
    yielded = Signal(object)
    finished = Signal(object)

    def __init__(self, layer: Image | Surface) -> None:
        super().__init__()
        self._layer_ref = weakref.ref(layer)
        self._request_event = threading.Event()
        self._terminate = False
        self._generation = 0
        self._gen_lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def request(self) -> None:
        with self._gen_lock:
            self._generation += 1
        self._request_event.set()
        thread = self._thread
        if thread is None or not thread.is_alive():
            self._terminate = False
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    def cancel(self) -> None:
        with self._gen_lock:
            self._generation += 1

    def stop(self) -> None:
        self._terminate = True
        with self._gen_lock:
            self._generation += 1
        self._request_event.set()
        thread, self._thread = self._thread, None
        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)

    def _run(self) -> None:
        while not self._terminate:
            self._request_event.wait()
            if self._terminate:
                return
            self._request_event.clear()
            while not self._terminate:
                with self._gen_lock:
                    generation = self._generation
                result = self._compute_once(generation)
                with self._gen_lock:
                    fresh = generation == self._generation
                if result is not None and fresh and not self._terminate:
                    self.finished.emit(result)
                if self._request_event.is_set():
                    self._request_event.clear()
                    continue
                break

    def _compute_once(
        self, generation: int
    ) -> tuple[np.ndarray, np.ndarray] | None:
        layer = self._layer_ref()
        if layer is None:
            return None

        fingerprint = histogram_fingerprint(layer)

        cached = get_cached_histogram(layer, fingerprint=fingerprint)
        if cached is not None:
            bin_edges = np.array(cached[0])
            counts = np.array(cached[1])
            with self._gen_lock:
                if generation != self._generation or self._terminate:
                    return None
            self.yielded.emit((bin_edges, counts))
            return (bin_edges, counts)

        try:
            gen = layer.histogram._compute_async_no_events(layer)
        except Exception:
            logger.warning('Histogram compute setup failed', exc_info=True)
            return None

        last: tuple[np.ndarray, np.ndarray] | None = None
        try:
            for bin_edges, counts in gen:
                with self._gen_lock:
                    stale = generation != self._generation
                if stale or self._terminate:
                    return None
                last = (bin_edges, counts)
                self.yielded.emit((bin_edges, counts))
        except Exception:
            logger.warning('Histogram compute failed', exc_info=True)
            return None

        if last is not None:
            set_cached_histogram(
                layer, last[0], last[1], fingerprint=fingerprint
            )

        return last


class QtHistogramWidget(QWidget):
    """Shared histogram visualization and settings content.

    Parameters
    ----------
    layer : Image
        The napari Image layer to visualize.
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
        mirror: bool = False,
    ) -> None:
        super().__init__(parent)
        self.layer = layer
        self.bin_edges, self.counts = _make_empty().values()
        self._constructed = False
        self._constructing_content = False
        self._mirror = mirror
        self._histogram_worker: _HistogramWorker | None = None
        self.theme = get_theme(get_settings().appearance.theme)

        cached = get_cached_histogram(self.layer)
        if cached is not None:
            self.bin_edges = np.array(cached[0])
            self.counts = np.array(cached[1])

        if mirror:
            self.layer.histogram.events.updated.connect(
                self._on_mirrored_histogram
            )
            self.layer.histogram.events.completed.connect(
                self._on_mirrored_histogram
            )
        else:
            for ev in (
                self.layer.histogram.events.bins,
                self.layer.histogram.events.max_samples,
                self.layer.histogram.events.mode,
                self.layer.histogram.events.log_scale,
                self.layer.events.data,
                self.layer.events.contrast_limits_range,
                self.layer.events.set_data,
            ):
                ev.connect(self._schedule_histogram_compute)

        self.layer.events.colormap.connect(self._on_colormap_change)
        self.layer.events.contrast_limits.connect(self.update_histogram)
        self.layer.events.gamma.connect(self.update_histogram)
        self.destroyed.connect(self._stop_histogram_worker)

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

    def _ensure_histogram_worker(self) -> _HistogramWorker:
        worker = self._histogram_worker
        if worker is None:
            worker = _HistogramWorker(self.layer)
            worker.yielded.connect(self._on_histogram_yield)
            worker.finished.connect(self._on_histogram_done)
            self._histogram_worker = worker
        return worker

    def _schedule_histogram_compute(self) -> None:
        if not self.layer.histogram.enabled:
            return
        cached = get_cached_histogram(self.layer)
        if cached is not None:
            self._apply_histogram(cached)
            return
        if self.isVisible():
            self._ensure_histogram_content()
        self._ensure_histogram_worker().request()

    def _apply_histogram(self, values: tuple[np.ndarray, np.ndarray]) -> None:
        """Display the given histogram and notify listeners about it."""
        self.bin_edges = np.array(values[0])
        self.counts = np.array(values[1])
        self.layer.histogram.events.updated(
            bin_edges=self.bin_edges, counts=self.counts
        )
        self.layer.histogram.events.completed(
            bin_edges=self.bin_edges, counts=self.counts
        )
        if self.isVisible():
            self._ensure_histogram_content()
        self.update_histogram()

    def _on_mirrored_histogram(self, event: Event) -> None:
        self.bin_edges = event.bin_edges
        self.counts = event.counts
        self.update_histogram()

    def _on_histogram_yield(self, args: tuple[np.ndarray, np.ndarray]) -> None:
        self.bin_edges, self.counts = args
        self.layer.histogram.events.updated(
            bin_edges=self.bin_edges, counts=self.counts
        )
        self.update_histogram()

    def _on_histogram_done(
        self, args: tuple[np.ndarray, np.ndarray] | None = None
    ) -> None:
        if args is not None:
            self.bin_edges, self.counts = args
        self.layer.histogram.events.completed(
            bin_edges=self.bin_edges, counts=self.counts
        )
        self.update_histogram()

    def cancel_histogram_compute(self) -> None:
        if self._histogram_worker is not None:
            self._histogram_worker.cancel()

    def _stop_histogram_worker(self) -> None:
        worker = self._histogram_worker
        self._histogram_worker = None
        if worker is None:
            return
        with contextlib.suppress(RuntimeError, TypeError):
            worker.yielded.disconnect()
            worker.finished.disconnect()
        worker.stop()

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
        disconnect_events(self.layer.histogram.events, self)
        disconnect_events(self.layer.events, self)
        self._stop_histogram_worker()

    def cleanup(self) -> None:
        """Disconnect event handlers and clean up child widgets."""
        disconnect_events(self.layer.histogram.events, self)
        disconnect_events(self.layer.events, self)
        self._stop_histogram_worker()
        if self._constructed:
            self.settings_widget.cleanup()
            self.histogram_canvas.cleanup()
