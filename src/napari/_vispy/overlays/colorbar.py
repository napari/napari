from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np

from napari._vispy.overlays.base import LayerOverlayMixin, VispyCanvasOverlay
from napari._vispy.visuals.colorbar import ColorBar
from napari.layers.utils.color_encoding import (
    ColorEncodingType,
    _calculate_contrast_limits,
)
from napari.utils.colormaps import ensure_colormap
from napari.utils.colormaps.colormap_utils import (
    _coerce_contrast_limits,
    _napari_cmap_to_vispy,
)

if TYPE_CHECKING:
    import numpy.typing as npt
    from numpy.typing import DTypeLike

    from napari._vispy.utils.qt_font import FontInfo
    from napari.components.overlays import ColorBarOverlay
    from napari.layers import Image, Points, Surface
    from napari.layers.style_mixin import StyledLayerMixin
    from napari.layers.utils.color_manager import ColorManager
    from napari.utils.colormaps import Colormap

"""The most rows of a legend of categories, so it does not fill the canvas."""
MAX_LEGEND_ROWS = 20


class IntensityLayerWrapper:
    def __init__(self, layer: Image | Surface) -> None:
        self.layer = layer

    @property
    def contrast_limits(self) -> tuple[float, float]:
        return self.layer.contrast_limits  # pyrefly: ignore [bad-return]

    @property
    def dtype(self) -> DTypeLike:
        return self.layer.dtype

    @property
    def gamma(self) -> float:
        return self.layer.gamma

    @property
    def colormap(self) -> Colormap:
        return self.layer.colormap

    @property
    def has_legend(self) -> bool:
        return True

    @property
    def categories(self) -> None:
        return None


# TODO: this is temporary while colormanager is still used by Points
class ColorManagerWrapper:
    def __init__(self, color_manager: ColorManager) -> None:
        self.color_manager = color_manager

    @property
    def contrast_limits(self) -> tuple[float, float] | None:
        return self.color_manager.contrast_limits

    @property
    def dtype(self) -> DTypeLike:
        return np.float32

    @property
    def gamma(self) -> float:
        return 1

    @property
    def colormap(self) -> Colormap:
        # categorical colormap not yet supported
        return self.color_manager.continuous_colormap

    @property
    def has_legend(self) -> bool:
        # only continuous colormaps are supported
        return self.contrast_limits is not None

    @property
    def categories(self) -> None:
        return None


class StyleChannelWrapper:
    def __init__(self, layer: StyledLayerMixin, channel: str) -> None:
        self.layer = layer
        self.channel = channel

    @property
    def _encoding_type(self) -> ColorEncodingType:
        return getattr(self.layer.style, self.channel).encoding_type

    @property
    def _quantitative(self) -> bool:
        return self._encoding_type == ColorEncodingType.QUANTITATIVE

    @property
    def has_legend(self) -> bool:
        # other encodings do not map features to colors through a colormap
        return self._encoding_type in (
            ColorEncodingType.QUANTITATIVE,
            ColorEncodingType.NOMINAL,
        )

    @property
    def categories(self) -> tuple[list[str], npt.NDArray] | None:
        """The labels and colors of the categories of a nominal encoding,
        in the order they are first used."""
        if self._encoding_type != ColorEncodingType.NOMINAL:
            return None
        encoding = getattr(self.layer.style, self.channel)
        values = self.layer.features[encoding.feature].unique()
        if len(values) <= MAX_LEGEND_ROWS:
            shown = values
        else:
            # the last row says how many are not shown
            shown = values[: MAX_LEGEND_ROWS - 1]
        labels = [str(value) for value in shown]
        colors = encoding.colormap.map(np.asarray(shown))
        if len(shown) < len(values):
            labels.append(f'… and {len(values) - len(shown)} more')
        return labels, colors

    @property
    def contrast_limits(self) -> tuple[float, float] | None:
        # only quantitative encodings have a colorbar
        if not self._quantitative:
            return None
        encoding = getattr(self.layer.style, self.channel)
        if encoding.contrast_limits is not None:
            return encoding.contrast_limits
        return _calculate_contrast_limits(
            self.layer.features[encoding.feature].to_numpy()
        )

    @property
    def dtype(self) -> DTypeLike:
        return np.float32

    @property
    def gamma(self) -> float:
        return 1

    @property
    def colormap(self) -> Colormap:
        # categorical colormap not yet supported
        if not self._quantitative:
            return ensure_colormap('gray')
        return getattr(self.layer.style, self.channel).colormap


class VispyColorBarOverlay(LayerOverlayMixin, VispyCanvasOverlay):
    overlay: ColorBarOverlay
    node: ColorBar
    # these have to be listed directly cause python doesn't have type intersections
    # (something like Layer & StyledLayerMixin)
    layer: Image | Surface | Points

    def __init__(
        self,
        *,
        font_info: FontInfo,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            node=ColorBar(font_info=font_info),
            font_info=font_info,
            **kwargs,
        )
        self.x_size = 50
        self.y_size = 250
        # labels and colors of the categories, when shown instead of the
        # gradient colorbar; decides which visual path the events update
        self._categories: tuple[list[str], npt.NDArray] | None = None

        self.source_wrapper: (
            IntensityLayerWrapper | ColorManagerWrapper | StyleChannelWrapper
        )
        if self.overlay.colormanager_attribute is not None:
            color_manager = getattr(
                self.layer, self.overlay.colormanager_attribute
            )
            self.source_wrapper = ColorManagerWrapper(color_manager)
            color_manager.events.contrast_limits.connect(self._on_data_change)
            color_manager.events.continuous_colormap.connect(
                self._on_colormap_change
            )
        elif self.overlay.style_channel is not None:
            style_wrapper = StyleChannelWrapper(
                cast('StyledLayerMixin', self.layer),
                self.overlay.style_channel,
            )
            self.source_wrapper = style_wrapper
            channel_event = getattr(
                style_wrapper.layer.style.events, self.overlay.style_channel
            )
            channel_event.connect(self._on_data_change)
            channel_event.connect(self._on_colormap_change)
            # contrast limits may be computed from the features
            self.layer.events.features.connect(self._on_data_change)
        else:
            self.source_wrapper = IntensityLayerWrapper(
                cast('Image | Surface', self.layer)
            )

            self.layer.events.colormap.connect(self._on_colormap_change)
            self.layer.events.contrast_limits.connect(self._on_data_change)
            self.layer.events.gamma.connect(self._on_gamma_change)

        self.overlay.events.size.connect(self._on_size_change)
        self.overlay.events.tick_length.connect(self._on_colorbar_style)
        self.overlay.events.box.connect(self._on_colorbar_style)
        self.overlay.events.box_color.connect(self._on_colorbar_style)
        self.overlay.events.color.connect(self._on_style_change)
        self.overlay.events.font_size.connect(self._on_font_size_change)

        self.viewer.canvas.events.background_color.connect(
            self._on_data_change
        )

        self.reset()

        self._on_data_change()

    @property
    def _color(self) -> Any:
        return (
            self.overlay.color
            if self.overlay.color is not None
            else self._get_fgcolor()
        )

    @property
    def _font_size(self) -> Any:
        return (
            self.overlay.font_size
            if self.overlay.font_size is not None
            else self._default_font_size
        )

    def _on_visible_change(self) -> None:
        super()._on_visible_change()
        if self.node.visible:
            # necessary to update outdated values since we skip updating when
            # invisible
            self._refresh_active()

    def _should_be_visible(self) -> bool:
        # e.g. a constant color encoding has nothing to show
        return super()._should_be_visible() and self.source_wrapper.has_legend

    def _on_data_change(self) -> None:
        """Switch between the gradient colorbar and the legend of categories,
        and update the one that is shown."""
        self._categories = self.source_wrapper.categories
        self.node.show_categories(self._categories is not None)
        self._on_visible_change()

    def _refresh_active(self) -> None:
        """Update the visuals of the gradient or of the legend of categories."""
        if self._categories is not None:
            self._update_categories()
        else:
            self._update_colorbar()

    def _update_colorbar(self) -> None:
        """Update the gradient colorbar and its ticks."""
        self._on_gamma_change()
        clim = self.source_wrapper.contrast_limits
        if clim is not None:
            self.node.set_data_and_clim(
                clim=_coerce_contrast_limits(clim).contrast_limits,
                dtype=self.source_wrapper.dtype,
            )
        self._on_colorbar_style()

    def _update_colorbar_style(self) -> None:
        """Update the colors and font of the gradient colorbar, and lay it
        out with the tick text."""
        clim = self.source_wrapper.contrast_limits
        if clim is None:
            return

        text_width, line_height = self.node.set_ticks_and_get_text_size(
            tick_length=self.overlay.tick_length,
            font_size=self._font_size,
            clim=_coerce_contrast_limits(clim).contrast_limits,
            color=self._color,
        )

        # Calculate proper layout with explicit spacing constants
        self.x_size = (
            self.overlay.size[0]  # Colorbar width
            + self.overlay.tick_length  # Tick marks length
            + text_width  # Text width with margins
        )
        self.y_size = self.overlay.size[1] + line_height / 2
        self._on_position_change()

    def _update_categories(self) -> None:
        """Update the legend of categories, which spans the overlay size."""
        categories = self._categories
        assert categories is not None
        labels, colors = categories
        self.node.set_categories(
            labels=labels,
            colors=colors,
            size=self.overlay.size,
            font_size=self._font_size,
            color=self._color,
        )
        # the labels are not part of the size, only the swatches are
        if labels:
            self.x_size, self.y_size = self.overlay.size
        else:
            self.x_size = self.y_size = 0
        self._on_position_change()

    def _on_gamma_change(self) -> None:
        if self.node.visible:
            self.node.set_gamma(self.source_wrapper.gamma)

    def _on_colormap_change(self) -> None:
        if self._categories is not None:
            return
        colormap = self.source_wrapper.colormap
        self.node.set_cmap(_napari_cmap_to_vispy(colormap))

    def _on_size_change(self) -> None:
        self.node.set_size(self.overlay.size)
        self._on_style_change()

    def _on_font_size_change(self) -> None:
        # this reroute needs to exist cause the base class uses
        # _on_font_size_change as well to connect to the settings
        self._on_style_change()

    def _on_colorbar_style(self) -> None:
        if self.node.visible and self._categories is None:
            self._update_colorbar_style()

    def _on_style_change(self) -> None:
        # update the visual style of whichever of the two is currently shown
        if self.node.visible:
            self._refresh_active()

    def reset(self) -> None:
        super().reset()
        self._on_data_change()
        self._on_colormap_change()
        self._on_size_change()
