from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np

from napari.layers import Layer
from napari.utils._dtype import normalize_dtype
from napari.utils.colormaps import AVAILABLE_COLORMAPS, ensure_colormap
from napari.utils.events import Event
from napari.utils.status_messages import format_float
from napari.utils.validators import _validate_increasing, validate_n_seq

validate_2_tuple = validate_n_seq(2)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from napari.components.histogram import Histogram


class IntensityVisualizationMixin(Layer):
    """A mixin that adds gamma, colormap, and contrast limits logic to Layers.

    When used, this should come before the Layer in the inheritance, e.g.:

        class Image(IntensityVisualizationMixin, Layer):
            def __init__(self):
                ...

    Note: `contrast_limits_range` is range extent available on the widget,
    and `contrast_limits` is the visible range (the set values on the widget)
    """

    if TYPE_CHECKING:
        # this one cannot be definned for real because for some reason it wins
        # over the Image and Surface definition...
        @property
        def dtype(self) -> np.dtype: ...

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        self.events.add(
            contrast_limits=Event,
            contrast_limits_range=Event,
            gamma=Event,
            colormap=Event,
            auto_contrast=Event,
        )
        self._gamma = 1.0
        self._colormap_name = ''
        self._contrast_limits_msg = ''
        self._contrast_limits: tuple[float, float] = (0, 1)
        self._contrast_limits_range: tuple[float, float] = (0, 1)
        self._auto_contrast_source: Literal['data', 'slice'] = 'slice'
        self._auto_contrast = False

        # circular imports
        from napari.components.histogram import Histogram
        from napari.components.overlays import ColorBarOverlay

        self._overlays.update({'colorbar': ColorBarOverlay()})

        self._histogram = Histogram()

    @property
    def histogram(self) -> Histogram:
        """Histogram model for this layer (settings only)."""
        return self._histogram

    def reset_contrast_limits(
        self,
        mode: Literal['data', 'slice'] | None = None,
        percentiles: tuple[float, float] | None = None,
    ) -> None:
        """Scale contrast limits to data range

        Parameters
        ----------
        mode : 'data' or 'slice', optional
            If the range should be calculated on the whole data, or only the
            visible slice.
        percentiles : pair of floats, optional
            Lower and upper percentiles (between 0 and 100) to use instead of
            the minimum and maximum, e.g. ``(1, 99)``, to ignore a few outlier
            values.
        """
        mode = mode or self._auto_contrast_source
        self.contrast_limits = self._calc_data_range(
            mode, percentiles=percentiles
        )

    def _calc_data_range(
        self,
        mode: Literal['data', 'slice'],
        percentiles: tuple[float, float] | None = None,
    ) -> tuple[float, float]:
        raise NotImplementedError

    def reset_contrast_limits_range(
        self, mode: Literal['data', 'slice'] | None = None
    ) -> None:
        """Scale contrast limits range to data type if dtype is an integer,
        or use the current maximum data range otherwise.

        Parameters
        ----------
        mode: 'data' or 'slice'
           If range should be calculated on whole data, or only visible slice.
        """
        dtype = normalize_dtype(self.dtype)
        if np.issubdtype(dtype, np.integer):
            info = np.iinfo(dtype)
            self.contrast_limits_range = (info.min, info.max)
        else:
            mode = mode or self._auto_contrast_source
            self.contrast_limits_range = self._calc_data_range(mode)

    @property
    def colormap(self):
        """napari.utils.Colormap: colormap for luminance images."""
        return self._colormap

    @colormap.setter
    def colormap(self, colormap):
        self._set_colormap(colormap)

    def _set_colormap(self, colormap):
        self._colormap = ensure_colormap(colormap)
        self._update_thumbnail()
        self.events.colormap()

    @property
    def colormaps(self):
        """tuple of str: names of available colormaps."""
        return tuple(AVAILABLE_COLORMAPS.keys())

    @property
    def colorbar(self):
        """Color Bar overlay."""
        return self._overlays['colorbar']

    @property
    def contrast_limits(self) -> tuple[float, float]:
        """list of float: Limits to use for the colormap."""
        return tuple(self._contrast_limits)

    @contrast_limits.setter
    def contrast_limits(self, contrast_limits: Sequence[float]):
        validate_2_tuple(contrast_limits)
        _validate_increasing(contrast_limits)
        self._contrast_limits_msg = (
            format_float(contrast_limits[0])
            + ', '
            + format_float(contrast_limits[1])
        )
        self._contrast_limits = tuple(contrast_limits)
        # make sure range slider is big enough to fit range
        newrange = list(self.contrast_limits_range)
        newrange[0] = min(newrange[0], contrast_limits[0])
        newrange[1] = max(newrange[1], contrast_limits[1])
        self._contrast_limits_range = newrange
        self._update_thumbnail()
        self.events.contrast_limits()

    @property
    def contrast_limits_range(self) -> tuple[float, float]:
        """The current valid range of the contrast limits."""
        return tuple(self._contrast_limits_range)

    @contrast_limits_range.setter
    def contrast_limits_range(self, value: Sequence[float | None]):
        """Set the valid range of the contrast limits.
        If either value is "None", the current range will be preserved.
        If the range overlaps the current contrast limits, the range will be set
        requested and there will be no change the contrast limits.
        If the requested contrast range limits are completely outside the
        current contrast limits, the range will be set as requested and the
        contrast limits will be reset to the new range.
        """
        validate_2_tuple(value)
        _validate_increasing(value)
        if list(value) == self.contrast_limits_range:
            return

        # if either value is "None", it just preserves the current range
        current_range = self.contrast_limits_range
        value = list(value)  # make sure it is mutable
        for i in range(2):
            value[i] = current_range[i] if value[i] is None else value[i]
        self._contrast_limits_range = tuple(value)
        self.events.contrast_limits_range()

        # make sure that the contrast limits fit within the new range
        # this also serves the purpose of emitting events.contrast_limits()
        # and updating the views/controllers
        if hasattr(self, '_contrast_limits') and any(self._contrast_limits):
            clipped_limits = np.clip(self.contrast_limits, *value)
            if clipped_limits[0] < clipped_limits[1]:
                self._contrast_limits = tuple(clipped_limits)
            else:
                self._contrast_limits = tuple(value)

    @property
    def gamma(self):
        return self._gamma

    @gamma.setter
    def gamma(self, value):
        self._gamma = float(value)
        self._update_thumbnail()
        self.events.gamma()

    @property
    def auto_contrast(self):
        """bool: Whether to automatically set contrast limits to the data range of each slice."""
        return self._auto_contrast

    @auto_contrast.setter
    def auto_contrast(self, value):
        self._auto_contrast = bool(value)
        self.events.auto_contrast()
        if self._auto_contrast:
            self.reset_contrast_limits()
