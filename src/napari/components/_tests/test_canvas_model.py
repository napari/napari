from unittest.mock import Mock

import numpy as np

from napari.components.canvas import Canvas
from napari.settings import get_settings
from napari.utils.theme import _themes


def test_background_color_follows_inplace_theme_change(monkeypatch):
    get_settings().appearance.theme = 'dark'
    canvas = Canvas()
    mock = Mock()
    canvas.events.background_color.connect(mock)

    monkeypatch.setattr(_themes['light'], 'canvas', '#00ff00')
    mock.assert_not_called()

    monkeypatch.setattr(_themes['dark'], 'canvas', '#ff0000')
    mock.assert_called_once()
    np.testing.assert_array_equal(canvas.background_color, [1, 0, 0, 1])


def test_background_color_override_ignores_theme_change(monkeypatch):
    get_settings().appearance.theme = 'dark'
    canvas = Canvas(background_color_override='white')
    mock = Mock()
    canvas.events.background_color.connect(mock)

    monkeypatch.setattr(_themes['dark'], 'canvas', '#ff0000')
    mock.assert_not_called()
    np.testing.assert_array_equal(canvas.background_color, [1, 1, 1, 1])


def test_background_color_updates_every_canvas(monkeypatch):
    """Equal canvases (e.g. of two open viewers) must all be notified."""
    get_settings().appearance.theme = 'dark'
    canvases = [Canvas(), Canvas()]
    assert canvases[0] == canvases[1]
    mocks = [Mock(), Mock()]
    for canvas, mock in zip(canvases, mocks, strict=True):
        canvas.events.background_color.connect(mock)

    monkeypatch.setattr(_themes['dark'], 'canvas', '#ff0000')
    for mock in mocks:
        mock.assert_called_once()
