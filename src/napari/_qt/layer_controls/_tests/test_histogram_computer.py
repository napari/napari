import threading

import numpy as np
import pytest
from qtpy.QtCore import QCoreApplication, QEvent, QObject

from napari._qt.layer_controls import _histogram_computer
from napari._qt.layer_controls._histogram_computer import (
    HistogramComputer,
    _HistogramWorker,
)
from napari.components.histogram import Histogram
from napari.layers import Image
from napari.utils.histogram import get_cached_histogram, set_cached_histogram


@pytest.fixture
def layer():
    return Image(np.linspace(0, 1, 64, dtype=np.float32).reshape(8, 8))


@pytest.fixture
def values():
    return np.linspace(0, 1, 5), np.ones(4)


def test_worker_uses_cached_values(monkeypatch, layer, values, qtbot):
    edges, counts = values
    set_cached_histogram(layer, edges, counts)

    def fail(*args, **kwargs):
        raise AssertionError('the histogram should not be recomputed')

    monkeypatch.setattr(Histogram, '_compute_async_no_events', fail)

    worker = _HistogramWorker(layer)
    result = worker._compute_once(0)
    assert result is not None
    np.testing.assert_allclose(result[0], edges)
    np.testing.assert_allclose(result[1], counts)


def test_worker_populates_the_cache(layer, qtbot):
    worker = _HistogramWorker(layer)
    result = worker._compute_once(0)
    assert result is not None

    cached = get_cached_histogram(layer)
    assert cached is not None
    np.testing.assert_allclose(cached[0], result[0])
    np.testing.assert_allclose(cached[1], result[1])


def test_worker_reuses_the_cache_of_the_previous_mode(
    monkeypatch, layer, qtbot
):
    """Each mode keeps its own histogram when switching back and forth."""
    modes: list[str] = []
    original = Histogram._compute_async_no_events

    def counting(self, layer):
        modes.append(self.mode)
        return original(self, layer)

    monkeypatch.setattr(Histogram, '_compute_async_no_events', counting)

    worker = _HistogramWorker(layer)
    worker._compute_once(0)
    layer.histogram.mode = 'full'
    worker._compute_once(0)
    layer.histogram.mode = 'canvas'
    worker._compute_once(0)

    assert modes == ['canvas', 'full']


@pytest.fixture
def computer(layer, qtbot):
    layer.histogram.enabled = True
    computer = HistogramComputer(layer)
    yield computer
    # Only a fallback for failing tests: leaked threads are detected before
    # this runs, so a test that starts the thread has to stop it itself.
    computer.stop()


@pytest.fixture
def published(layer):
    """Names of the result events emitted by the layer histogram."""
    names = []
    layer.histogram.events.updated.connect(lambda e: names.append(e.type))
    layer.histogram.events.completed.connect(lambda e: names.append(e.type))
    return names


def test_computer_publishes_results(layer, computer, published, qtbot):
    worker = computer._worker
    assert worker.parent() is computer
    assert not worker.isRunning()

    computer.schedule()
    qtbot.waitUntil(lambda: 'completed' in published, timeout=5000)

    assert published == ['updated', 'completed']
    assert get_cached_histogram(layer) is not None
    computer.stop()


def test_computer_publishes_cached_values_without_thread(
    layer, values, computer, published
):
    set_cached_histogram(layer, *values)
    computer.schedule()

    assert published == ['updated', 'completed']
    assert not computer._worker.isRunning()


def test_computer_does_nothing_when_disabled(layer, computer, published):
    layer.histogram.enabled = False
    computer.schedule()

    assert not computer._worker.isRunning()
    assert published == []


def test_computer_reacts_to_layer_changes(layer, computer, published, qtbot):
    layer.histogram.bins = 16
    qtbot.waitUntil(lambda: 'completed' in published, timeout=5000)
    assert len(get_cached_histogram(layer)[1]) == 16

    published.clear()
    layer.data = np.ones((8, 8), dtype=np.float32)
    qtbot.waitUntil(lambda: 'completed' in published, timeout=5000)
    computer.stop()


def test_stopped_computer_stays_stopped(layer, computer, published, qtbot):
    with qtbot.waitSignal(computer._worker.computed, timeout=5000):
        computer.schedule()

    computer.stop()
    assert computer._worker.isFinished()
    published.clear()

    computer.schedule()
    computer._worker.request()
    layer.histogram.mode = 'full'
    assert not computer._worker.isRunning()
    assert published == []


def test_result_delivered_after_stop_is_dropped(values, computer, published):
    computer.stop()
    computer._on_yielded(values)
    computer._on_computed(values)
    assert published == []


def test_worker_stopped_when_owner_destroyed_without_stop(layer, qtbot):
    """Deleting the owner must not delete a still-running child QThread."""
    owner = QObject()
    worker = HistogramComputer(layer, parent=owner)._worker
    worker.request()
    assert worker.isRunning()

    owner.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    # The worker was stopped (not aborted) and deleted with its owner.
    with pytest.raises(RuntimeError):
        worker.isRunning()


def test_worker_detached_when_stop_times_out(monkeypatch, computer, qtbot):
    release = threading.Event()
    entered = threading.Event()

    def blocking(self, layer):
        entered.set()
        release.wait(5)
        yield from ()

    monkeypatch.setattr(Histogram, '_compute_async_no_events', blocking)
    monkeypatch.setattr(_HistogramWorker, 'STOP_TIMEOUT_MS', 10)

    worker = computer._worker
    computer.schedule()
    assert entered.wait(5)

    computer.stop()
    assert worker.parent() is None
    assert worker in _histogram_computer._DETACHED_WORKERS
    assert not _histogram_computer._wait_for_detached_workers(10)

    release.set()
    assert _histogram_computer._wait_for_detached_workers(5000)
    qtbot.waitUntil(
        lambda: worker not in _histogram_computer._DETACHED_WORKERS,
        timeout=5000,
    )
    # repeated stop must not touch the already deleted worker
    computer.stop()
