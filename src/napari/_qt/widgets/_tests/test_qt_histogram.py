import numpy as np
import pytest

from napari._qt.widgets.qt_histogram import QtHistogramWidget, _HistogramWorker
from napari._qt.widgets.qt_histogram_settings import QtHistogramSettingsWidget
from napari.components.histogram import Histogram
from napari.layers import Image
from napari.utils.histogram import get_cached_histogram, set_cached_histogram


def test_qt_histogram_settings_mode_sync(qtbot):
    """Settings widget mode combobox should sync bidirectionally with model."""
    layer = Image(np.random.rand(10, 10))
    model = layer.histogram
    widget = QtHistogramSettingsWidget(model)
    qtbot.addWidget(widget)

    # Default state
    assert widget.mode_combobox.currentText() == 'canvas'
    assert model.mode == 'canvas'

    # UI → model: changing combobox updates model
    widget.mode_combobox.setCurrentText('full')
    assert model.mode == 'full'

    # Model → UI: changing model updates combobox
    model.mode = 'canvas'
    assert widget.mode_combobox.currentText() == 'canvas'

    widget.cleanup()


def test_qt_histogram_settings_log_scale_sync(qtbot):
    """Settings widget log scale checkbox should sync bidirectionally with model."""
    layer = Image(np.random.rand(10, 10))
    model = layer.histogram
    widget = QtHistogramSettingsWidget(model)
    qtbot.addWidget(widget)

    # Default state
    assert not widget.log_scale_checkbox.isChecked()
    assert not model.log_scale

    # UI → model: toggling checkbox updates model
    widget.log_scale_checkbox.setChecked(True)
    assert model.log_scale

    # Model → UI: changing model updates checkbox
    model.log_scale = False
    assert not widget.log_scale_checkbox.isChecked()

    widget.cleanup()


def test_qt_histogram_content_composition_and_cleanup(qtbot):
    """Content widget should create histogram + settings children and clean up."""
    layer = Image(np.random.rand(10, 10))
    content = QtHistogramWidget(layer)
    qtbot.addWidget(content)
    content._ensure_histogram_content()

    # Both child widgets exist
    assert content.histogram_canvas is not None
    assert content.settings_widget is not None
    assert content.settings_widget.mode_combobox is not None
    assert content.settings_widget.log_scale_checkbox is not None

    # Settings controls are functional
    content.settings_widget.mode_combobox.setCurrentText('full')
    assert layer.histogram.mode == 'full'
    content.settings_widget.log_scale_checkbox.setChecked(True)
    assert layer.histogram.log_scale

    # Cleanup does not crash
    content.cleanup()


def test_qt_histogram_widget_shows_computed(qtbot):
    """The widget renders the computed histogram via updated/completed events."""
    layer = Image(np.linspace(0, 1, 64, dtype=np.float32).reshape(8, 8))
    widget = QtHistogramWidget(layer)
    widget._ensure_histogram_content()
    qtbot.addWidget(widget)

    _, counts = layer.histogram.compute(layer)

    assert len(counts) == 256
    # The visual was fed data (no crash) and the canvas is alive.
    assert widget.histogram_canvas.histogram_visual is not None
    widget.cleanup()


def test_qt_histogram_widget_uses_cached_histogram(qtbot):
    """A cached histogram is displayed without starting a computation."""
    layer = Image(np.linspace(0, 1, 64, dtype=np.float32).reshape(8, 8))
    layer.histogram.enabled = True
    edges = np.linspace(0, 1, 5)
    counts = np.ones(4)
    set_cached_histogram(layer, edges, counts)

    widget = QtHistogramWidget(layer)
    qtbot.addWidget(widget)
    widget._schedule_histogram_compute()

    np.testing.assert_allclose(widget.bin_edges, edges)
    np.testing.assert_allclose(widget.counts, counts)
    assert widget._histogram_worker is None

    widget.cleanup()


def test_qt_histogram_widget_initializes_from_cache(qtbot):
    """A widget created for a layer with a cached histogram shows it."""
    layer = Image(np.linspace(0, 1, 64, dtype=np.float32).reshape(8, 8))
    edges = np.linspace(0, 1, 5)
    counts = np.ones(4)
    set_cached_histogram(layer, edges, counts)

    widget = QtHistogramWidget(layer)
    qtbot.addWidget(widget)

    np.testing.assert_allclose(widget.bin_edges, edges)
    np.testing.assert_allclose(widget.counts, counts)

    widget.cleanup()


def test_histogram_visual_update_lut_line_clims_equal(qtbot):
    """LUT line should handle equal clim values gracefully."""
    layer = Image(np.linspace(0, 1, 64, dtype=np.float32).reshape(8, 8))
    widget = QtHistogramWidget(layer)
    widget._ensure_histogram_content()
    qtbot.addWidget(widget)

    visual = widget.histogram_canvas.histogram_visual
    bin_edges, counts = layer.histogram.compute(layer)

    # Call with clims where min == max
    visual.set_data(
        bin_edges=bin_edges,
        counts=counts,
        gamma=1.0,
        clims=(0.5, 0.5),  # equal clims
        data_range=(0, 1),
    )
    # Should not crash; uses the else branch in _update_lut_line
    assert visual._clims == (0.5, 0.5)

    widget.cleanup()


def test_histogram_visual_destroy(qtbot):
    """Calling destroy on the histogram visual should clean up sub-visuals."""
    layer = Image(np.linspace(0, 1, 64, dtype=np.float32).reshape(8, 8))
    widget = QtHistogramWidget(layer)
    widget._ensure_histogram_content()
    qtbot.addWidget(widget)

    visual = widget.histogram_canvas.histogram_visual

    # destroy should not crash
    visual.destroy()

    widget.cleanup()


def test_histogram_visual_update_bars_empty(qtbot):
    """_update_bars with fewer than 2 bins should call _set_empty_data."""
    layer = Image(np.linspace(0, 1, 64, dtype=np.float32).reshape(8, 8))
    widget = QtHistogramWidget(layer)
    widget._ensure_histogram_content()
    qtbot.addWidget(widget)

    visual = widget.histogram_canvas.histogram_visual

    # Call _update_bars directly with a single bin (len(bins) < 2)
    visual._bin_edges = np.array([0.0])
    visual._counts = np.array([5.0])
    visual._update_bars()
    # Should not crash; calls _set_empty_data internally
    # After _set_empty_data, the bars mesh should have 3 dummy vertices
    assert visual._bars.mesh_data.get_vertices() is not None

    widget.cleanup()


def test_histogram_visual_update_bars_zero_range(qtbot):
    """_update_bars should handle zero bin range (all bins identical)."""
    layer = Image(np.linspace(0, 1, 64, dtype=np.float32).reshape(8, 8))
    widget = QtHistogramWidget(layer)
    widget._ensure_histogram_content()
    qtbot.addWidget(widget)

    visual = widget.histogram_canvas.histogram_visual

    # All bins have the same value → bin_range == 0 → should use bin_range = 1
    visual._bin_edges = np.array([5.0, 5.0, 5.0], dtype=np.float32)
    visual._counts = np.array([10.0, 5.0], dtype=np.float32)
    visual._update_bars()
    # Should not crash; with 2 bins, should produce 8 vertices (4 per bar)
    vertices = visual._bars.mesh_data.get_vertices()
    assert vertices is not None
    assert len(vertices) == 8, (
        'zero-range bars should produce 8 vertices for 2 bins'
    )

    widget.cleanup()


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
    from napari._qt.widgets.qt_histogram import _HistogramWorker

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
    from napari._qt.widgets.qt_histogram import _HistogramWorker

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
