"""Background computation of layer histograms for the layer controls."""

from __future__ import annotations

import atexit
import logging
import threading
import time
import weakref
from typing import TYPE_CHECKING

import numpy as np
from qtpy.QtCore import QObject, QThread, Signal

from napari.utils.events import disconnect_events
from napari.utils.histogram import (
    get_cached_histogram,
    histogram_fingerprint,
    set_cached_histogram,
)

if TYPE_CHECKING:
    from napari.layers import Image, Surface

logger = logging.getLogger(__name__)


# Workers whose thread did not finish within the stop timeout. They are
# detached from their parent (deleting a running QThread aborts the
# process), so a strong reference is kept here until the thread finishes.
# The plan is to move thread handler to the viewer, but it requires a bit more refactoring,
# so for now we keep a global set.
_DETACHED_WORKERS: set[_HistogramWorker] = set()

# Longest total delay of the interpreter exit caused by detached workers.
_EXIT_TIMEOUT_MS = 3000


def _wait_for_detached_workers(timeout_ms: int) -> bool:
    """Wait for all detached workers, at most ``timeout_ms`` in total.

    Returns whether all of them finished.
    """
    deadline = time.monotonic() + timeout_ms / 1000
    return all(
        worker.wait(max(0, int((deadline - time.monotonic()) * 1000)))
        for worker in list(_DETACHED_WORKERS)
    )


@atexit.register
def _finish_detached_workers() -> None:
    """Let detached workers finish before the interpreter shuts down."""
    if not _wait_for_detached_workers(_EXIT_TIMEOUT_MS):
        logger.warning(
            'Exiting while a histogram computation is still running'
        )


class _HistogramWorker(QThread):
    """Long-lived thread computing histograms on request.

    Requests that arrive while a computation is running are coalesced:
    the running computation is abandoned as stale and a single new one
    starts with the latest layer state.
    """

    # ``stop`` blocks the GUI thread, so wait only long enough for an idle
    # thread to exit. A busy one is detached and finishes in the background.
    STOP_TIMEOUT_MS = 100

    yielded = Signal(object)
    # ``QThread`` already defines ``finished`` (thread exit), hence the name.
    computed = Signal(object)

    def __init__(
        self, layer: Image | Surface, parent: QObject | None = None
    ) -> None:
        super().__init__(parent)
        self._layer_ref = weakref.ref(layer)
        self._request_event = threading.Event()
        self._generation = 0
        self._gen_lock = threading.Lock()
        self._stopped = False

    @property
    def stopped(self) -> bool:
        """Whether ``stop`` has been called."""
        return self._stopped

    def request(self) -> None:
        """Request a computation, starting the thread on the first call.

        Does nothing once the worker has been stopped.
        """
        if self._stopped:
            return
        with self._gen_lock:
            self._generation += 1
        self._request_event.set()
        if not self.isRunning():
            self.start()

    def cancel_generation(self) -> None:
        """Marks the current generation as stale."""
        with self._gen_lock:
            self._generation += 1

    def stop(self) -> None:
        """Stop the thread, waiting at most ``STOP_TIMEOUT_MS`` for it to exit.

        If the thread is still busy (e.g. loading a chunk), it is detached
        from its parent and deleted once it finishes. Stopping is final:
        later calls to ``stop`` and ``request`` do nothing.
        """
        if self._stopped:
            return
        self._stopped = True
        self.requestInterruption()
        self.cancel_generation()
        self._request_event.set()
        if not self.isRunning() or self.wait(self.STOP_TIMEOUT_MS):
            return
        logger.debug(
            'Histogram worker did not stop within %d ms', self.STOP_TIMEOUT_MS
        )
        self.setParent(None)
        _DETACHED_WORKERS.add(self)
        self.finished.connect(self._release_detached)

    def _release_detached(self) -> None:
        _DETACHED_WORKERS.discard(self)
        self.deleteLater()

    def _is_stale(self, generation: int) -> bool:
        with self._gen_lock:
            return (
                generation != self._generation
                or self.isInterruptionRequested()
            )

    def run(self) -> None:
        while not self.isInterruptionRequested():
            self._request_event.wait()
            self._request_event.clear()
            if self.isInterruptionRequested():
                return
            with self._gen_lock:
                generation = self._generation
            result = self._compute_once(generation)
            if result is not None and not self._is_stale(generation):
                self.computed.emit(result)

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
            if self._is_stale(generation):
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
                if self._is_stale(generation):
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


class HistogramComputer(QObject):
    """Keep the histogram of a layer up to date in a background thread.

    Recomputes the histogram when the layer or its histogram settings change,
    and publishes the results in the main thread through the ``updated``
    (partial result) and ``completed`` events of ``layer.histogram``. It knows
    nothing about the widgets displaying the histogram.

    The owner has to call ``stop`` when the histogram is no longer needed.

    Parameters
    ----------
    layer : Image or Surface
        The napari layer for which to compute the histogram.
    parent : QObject, optional
        Parent object.
    """

    def __init__(
        self, layer: Image | Surface, parent: QObject | None = None
    ) -> None:
        super().__init__(parent)
        self._layer = layer
        # the thread starts on the first request
        self._worker = _HistogramWorker(layer, parent=self)
        self._worker.yielded.connect(self._on_yielded)
        self._worker.computed.connect(self._on_computed)
        # Safety net if this object is destroyed without ``stop()``: deleting
        # a still-running child QThread aborts the process. ``destroyed`` is
        # emitted before children are deleted, and the slot belongs to the
        # worker, not to the dying object.
        self.destroyed.connect(self._worker.stop)

        for event in (
            layer.histogram.events.bins,
            layer.histogram.events.max_samples,
            layer.histogram.events.mode,
            layer.histogram.events.log_scale,
            layer.events.data,
            layer.events.contrast_limits_range,
            layer.events.set_data,
        ):
            event.connect(self.schedule)

    def schedule(self) -> None:
        """Publish the cached histogram or request its computation.

        Does nothing if the histogram is disabled or after ``stop``.
        """
        if self._worker.stopped or not self._layer.histogram.enabled:
            return
        cached = get_cached_histogram(self._layer)
        if cached is None:
            self._worker.request()
            return
        values = np.array(cached[0]), np.array(cached[1])
        self._on_yielded(values)
        self._on_computed(values)

    def cancel(self) -> None:
        """Abandon the running computation, if any."""
        self._worker.cancel_generation()

    def stop(self) -> None:
        """Disconnect from the layer and stop the thread. This is final."""
        disconnect_events(self._layer.histogram.events, self)
        disconnect_events(self._layer.events, self)
        self._worker.stop()

    # Results are delivered through the event loop, so they may still arrive
    # after the worker has been stopped.

    def _on_yielded(self, values: tuple[np.ndarray, np.ndarray]) -> None:
        if self._worker.stopped:
            return
        bin_edges, counts = values
        self._layer.histogram.events.updated(
            bin_edges=bin_edges, counts=counts
        )

    def _on_computed(self, values: tuple[np.ndarray, np.ndarray]) -> None:
        if self._worker.stopped:
            return
        bin_edges, counts = values
        self._layer.histogram.events.completed(
            bin_edges=bin_edges, counts=counts
        )
