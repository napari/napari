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
    from numpy.typing import DTypeLike

    from napari._vispy.utils.qt_font import FontInfo
    from napari.components.overlays import ColorBarOverlay
    from napari.layers import Image, Points, Surface
    from napari.layers.style_mixin import StyledLayerMixin
    from napari.layers.utils.color_manager import ColorManager
    from napari.utils.colormaps import Colormap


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


class StyleChannelWrapper:
    def __init__(self, layer: StyledLayerMixin, channel: str) -> None:
        self.layer = layer
        self.channel = channel

    @property
    def _quantitative(self) -> bool:
        encoding = getattr(self.layer.style, self.channel)
        return encoding.encoding_type == ColorEncodingType.QUANTITATIVE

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
    # layers that can have a colorbar: intensity layers use their colormap,
    # Points (until it uses style encodings) their ColorManager, and styled
    # layers the colorbar of a style channel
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
            # this also fires for in-place changes, like a new colormap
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
        self.overlay.events.tick_length.connect(self._on_ticks_change)
        self.overlay.events.font_size.connect(self._on_ticks_change)
        self.overlay.events.box.connect(self._on_ticks_change)
        self.overlay.events.box_color.connect(self._on_ticks_change)
        self.overlay.events.color.connect(self._on_ticks_change)

        self.viewer.canvas.events.background_color.connect(
            self._on_data_change
        )

        self.reset()

        self._on_data_change()

    def _on_visible_change(self) -> None:
        super()._on_visible_change()
        # necessary to update outdated values since we skip updating when
        # invisible
        self._on_gamma_change()
        self._on_ticks_change()

    def _on_data_change(self) -> None:
        # TODO: this branching is unfortunately necessary for now until we
        #       support some kind of colorbar for categorical data
        # currently unsupported path of categorical colormap
        # we just make invisible and bail out, and everywhere else
        # we make sure to not update things when invisible
        clim = self.source_wrapper.contrast_limits
        if clim is None:
            self.node.visible = False
        else:
            self._on_visible_change()
            self.node.set_data_and_clim(
                clim=_coerce_contrast_limits(clim).contrast_limits,
                dtype=self.source_wrapper.dtype,
            )

    def _on_gamma_change(self) -> None:
        if self.node.visible:
            self.node.set_gamma(self.source_wrapper.gamma)

    def _on_colormap_change(self) -> None:
        colormap = self.source_wrapper.colormap
        self.node.set_cmap(_napari_cmap_to_vispy(colormap))

    def _on_size_change(self) -> None:
        self.node.set_size(self.overlay.size)
        self._on_ticks_change()

    def _on_font_size_change(self) -> None:
        # this reroute needs to exist cause the base class uses
        # _on_font_size_change as well to connect to the settings
        self._on_ticks_change()

    def _on_ticks_change(self) -> None:
        # set color to the negative of theme background.
        # the reason for using the `as_hex` here is to avoid
        # `UserWarning` which is emitted when RGB values are above 1
        if not self.node.visible:
            return
        if self.source_wrapper.contrast_limits is None:
            return

        color = self.overlay.color

        if self.overlay.color is not None:
            color = self.overlay.color
        else:
            color = self._get_fgcolor()

        font_size = (
            self.overlay.font_size
            if self.overlay.font_size is not None
            else self._default_font_size
        )

        text_width, line_height = self.node.set_ticks_and_get_text_size(
            tick_length=self.overlay.tick_length,
            font_size=font_size,
            clim=_coerce_contrast_limits(
                self.source_wrapper.contrast_limits
            ).contrast_limits,
            color=color,
        )

        # Calculate proper layout with explicit spacing constants
        self.x_size = (
            self.overlay.size[0]  # Colorbar width
            + self.overlay.tick_length  # Tick marks length
            + text_width  # Text width with margins
        )
        self.y_size = self.overlay.size[1] + line_height / 2

        self._on_position_change()

    def reset(self) -> None:
        super().reset()
        self._on_data_change()
        self._on_colormap_change()
        self._on_size_change()
