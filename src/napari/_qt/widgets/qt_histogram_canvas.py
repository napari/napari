"""QPainter-based widget that draws a histogram with a LUT overlay."""

from __future__ import annotations

from typing import Literal, TypeAlias

import numpy as np
from qtpy.QtCore import QPointF, QSize, Qt
from qtpy.QtGui import (
    QColor,
    QPainter,
    QPaintEvent,
    QPen,
    QPolygonF,
    QTransform,
)
from qtpy.QtWidgets import QSizePolicy, QWidget

RGBA: TypeAlias = tuple[float, float, float, float]
# 1D bin edges, ``n_bins + 1`` long.
BinEdges: TypeAlias = np.ndarray[tuple[int], np.dtype[np.floating]]
# 1D per-bin counts; integer, or float once log scale is applied.
Counts: TypeAlias = np.ndarray[tuple[int], np.dtype[np.number]]
# ``(n, 2)`` array of ``(x, y)`` points in normalized coordinates.
Points2D: TypeAlias = np.ndarray[tuple[int, Literal[2]], np.dtype[np.float64]]

# Default histogram canvas dimensions
_DEFAULT_WIDTH = 300
_DEFAULT_HEIGHT = 150
_DEFAULT_MIN_HEIGHT = 100
# Fraction of the plot range left empty on each side.
_MARGIN = 0.01


def _bars_outline(bin_edges: BinEdges, counts: Counts) -> Points2D:
    """Return the step outline of a histogram in normalized coordinates.

    The outline starts and ends on the x axis, so it can be filled as a
    single polygon instead of one rectangle per bin.

    Parameters
    ----------
    bin_edges : np.ndarray of float, shape (n_bins + 1,)
        Bin edges.
    counts : np.ndarray of number, shape (n_bins,)
        Count for each bin.

    Returns
    -------
    np.ndarray of float64, shape (2 * n_bins + 2, 2)
        ``(x, y)`` points in ``[0, 1]``.
        Empty ``(0, 2)`` array when there is nothing to draw.
    """
    if len(bin_edges) < 2 or len(counts) == 0:
        return np.empty((0, 2), dtype=np.float64)

    edges = np.asarray(bin_edges[: len(counts) + 1], dtype=np.float64)
    bin_min = edges[0]
    bin_range = edges[-1] - bin_min
    if bin_range == 0:
        bin_range = 1.0

    heights = np.asarray(counts, dtype=np.float64)
    max_count = float(np.max(heights))
    if max_count == 0:
        max_count = 1.0

    xs = np.repeat((edges - bin_min) / bin_range, 2)
    ys = np.concatenate(([0.0], np.repeat(heights / max_count, 2), [0.0]))
    return np.column_stack([xs, ys])


def _lut_line(
    clims: tuple[float, float],
    gamma: float,
    data_range: tuple[float, float],
    npoints: int = 256,
) -> Points2D:
    """Return the LUT line (clim markers + gamma curve) in normalized coords.

    The path goes up the left contrast limit, follows the gamma curve to the
    right contrast limit, and goes back down to the x axis.

    Returns
    -------
    np.ndarray of float64, shape (n, 2)
        ``(x, y)`` points in ``[0, 1]``.
    """
    clim_min, clim_max = clims
    data_min, data_max = data_range
    range_size = data_max - data_min
    if range_size == 0:
        range_size = 1

    x_min = float(np.clip((clim_min - data_min) / range_size, 0, 1))
    x_max = float(np.clip((clim_max - data_min) / range_size, 0, 1))

    if x_max > x_min:
        x_gamma = np.linspace(x_min, x_max, npoints)
        y_gamma = np.power((x_gamma - x_min) / (x_max - x_min), gamma)
    else:
        x_gamma = np.array([x_min])
        y_gamma = np.array([0.5])

    xs = np.concatenate(([x_min, x_min], x_gamma, [x_max, x_max]))
    ys = np.concatenate(([0.0, 1.0], y_gamma, [1.0, 0.0]))
    return np.column_stack([xs, ys])


def _to_polygon(points: Points2D) -> QPolygonF:
    return QPolygonF([QPointF(float(x), float(y)) for x, y in points])


class QtHistogramCanvas(QWidget):
    """Widget drawing a histogram, its axes and a LUT line with QPainter.

    Geometry is kept in normalized ``[0, 1]`` coordinates (x: data range,
    y: count relative to the largest bin) and mapped to the widget rectangle
    at paint time, so resizing needs no recomputation.

    Unlike an OpenGL canvas, this widget can be freely reparented between
    top-level windows (for example when its dock widget is floated).
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(_DEFAULT_MIN_HEIGHT)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)

        self._gamma = 1.0
        self._clims: tuple[float, float] | None = None
        self._data_range: tuple[float, float] | None = None

        self._background_color: RGBA = (0.0, 0.0, 0.0, 1.0)
        self._bar_color: RGBA = (0.8, 0.8, 0.8, 0.8)
        self._lut_color: RGBA = (1.0, 1.0, 0.0, 0.9)
        self._axes_color: RGBA = (0.5, 0.5, 0.5, 1.0)

        self._bars = QPolygonF()
        self._lut = QPolygonF()

    def sizeHint(self) -> QSize:
        return QSize(_DEFAULT_WIDTH, _DEFAULT_HEIGHT)

    def set_data(
        self,
        bin_edges: BinEdges | None = None,
        counts: Counts | None = None,
        gamma: float = 1.0,
        clims: tuple[float, float] | None = None,
        data_range: tuple[float, float] | None = None,
    ) -> None:
        """Update the histogram data and schedule a repaint.

        Calling it without ``bin_edges`` or ``counts`` clears the plot.

        Parameters
        ----------
        bin_edges : np.ndarray of float, shape (n_bins + 1,), optional
            Bin edges from histogram computation.
        counts : np.ndarray of number, shape (n_bins,), optional
            Count values for each bin.
        gamma : float, optional
            Gamma value for the LUT curve.
        clims : tuple[float, float], optional
            Contrast limits (min, max).
        data_range : tuple[float, float], optional
            Full data range (min, max) used to place the contrast limits.
        """
        if (
            bin_edges is None
            or counts is None
            or len(bin_edges) == 0
            or len(counts) == 0
        ):
            self.clear()
            return

        self._gamma = gamma
        self._clims = clims
        self._data_range = data_range

        self._bars = _to_polygon(_bars_outline(bin_edges, counts))
        if clims is not None and data_range is not None:
            self._lut = _to_polygon(_lut_line(clims, gamma, data_range))
        else:
            self._lut = QPolygonF()
        self.update()

    def clear(self) -> None:
        """Remove all plotted data, leaving only the background."""
        self._gamma = 1.0
        self._clims = None
        self._data_range = None
        self._bars = QPolygonF()
        self._lut = QPolygonF()
        self.update()

    def has_data(self) -> bool:
        """Whether there is a histogram to draw."""
        return not self._bars.isEmpty()

    def set_style(
        self,
        background_color: RGBA | None = None,
        bar_color: RGBA | None = None,
        lut_color: RGBA | None = None,
        axes_color: RGBA | None = None,
    ) -> None:
        """Set colors (RGBA floats in ``[0, 1]``) and schedule a repaint."""
        if background_color is not None:
            self._background_color = background_color
        if bar_color is not None:
            self._bar_color = bar_color
        if lut_color is not None:
            self._lut_color = lut_color
        if axes_color is not None:
            self._axes_color = axes_color
        self.update()

    def _data_transform(self) -> QTransform:
        """Map normalized ``[0, 1]`` coordinates to widget pixels (y up)."""
        scale_x = self.width() / (1 + 2 * _MARGIN)
        scale_y = self.height() / (1 + 2 * _MARGIN)
        return QTransform(
            scale_x,
            0,
            0,
            -scale_y,
            scale_x * _MARGIN,
            self.height() - scale_y * _MARGIN,
        )

    def paintEvent(self, event: QPaintEvent | None) -> None:
        painter = QPainter(self)
        try:
            painter.fillRect(
                self.rect(), QColor.fromRgbF(*self._background_color)
            )
            if not self.has_data():
                return

            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setTransform(self._data_transform())

            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor.fromRgbF(*self._bar_color))
            painter.drawPolygon(self._bars)
            painter.setBrush(Qt.BrushStyle.NoBrush)

            axes_pen = QPen(QColor.fromRgbF(*self._axes_color), 1.0)
            axes_pen.setCosmetic(True)
            painter.setPen(axes_pen)
            painter.drawLine(QPointF(0, 0), QPointF(1, 0))
            painter.drawLine(QPointF(0, 0), QPointF(0, 1))

            if not self._lut.isEmpty():
                lut_pen = QPen(QColor.fromRgbF(*self._lut_color), 2.0)
                lut_pen.setCosmetic(True)
                lut_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                lut_pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
                painter.setPen(lut_pen)
                painter.drawPolyline(self._lut)
        finally:
            painter.end()
