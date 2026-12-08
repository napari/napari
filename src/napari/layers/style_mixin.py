from __future__ import annotations

import warnings
from functools import wraps
from typing import TYPE_CHECKING, Any, ClassVar, cast

import numpy as np

from napari.layers.utils._color_manager_constants import ColorMode
from napari.layers.utils.color_encoding import (
    DEFAULT_COLOR_CYCLE,
    ColorEncoding,
    ColorEncodingType,
    ManualColorEncoding,
    NominalColorEncoding,
    QuantitativeColorEncoding,
    _update_color_encoding,
)
from napari.layers.utils.style_encoding import (
    StyleCollection,
    _get_current_style_value,
    _ManualStyleEncoding,
)
from napari.utils.color import ColorArray, ColorValue
from napari.utils.colormaps import ensure_colormap
from napari.utils.colormaps.categorical_colormap import CategoricalColormap
from napari.utils.colormaps.standardize_color import hex_to_name, rgb_to_hex
from napari.utils.events import Event
from napari.utils.events.event import WarningEmitter
from napari.utils.events.migrations import deprecation_warning_event
from napari.utils.migrations import (
    RenamedProperty,
    deprecated_constructor_arg_by_attr,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    import pandas as pd

    from napari.components.overlays import Overlay
    from napari.layers.utils.color_transformations import ColorType
    from napari.layers.utils.style_encoding import IndicesType
    from napari.utils.events import EmitterGroup, EventedDict


class StyledLayerMixin:
    """A mixin that adds style encodings derived from features.

    Used as follows:

        class Points(StyledLayerMixin, Layer):
            class Style(StyleCollection):
                face_color: ColorEncoding = ConstantColorEncoding(constant='white')

    The layer must have features and feature_defaults, and is
    responsible for keeping the style in sync with the number of elements
    (see _apply, _delete and _paste).

    Everything else is derived from the Style of the layer. For each
    color channel (e.g. face_color), this adds:

    - face_color and current_face_color attributes and events;
    - a face_colorbar overlay, shown for quantitative encodings;
    - a refresh of the encoded values when features is set;
    - the deprecated attributes, events and constructor arguments that
      predate style encodings: face_color_mode, face_color_cycle,
      face_colormap and face_contrast_limits.

    The face_color constructor argument is also supported, but hidden
    from the signature in favor of style.
    Layers can override any of these by defining them in their class.

    Channels that were renamed (e.g. edge_color to border_color)
    are listed in _legacy_channel_names: the old names become deprecated
    aliases of the attributes, events and constructor arguments, and the
    deprecated ColorManager attributes keep their old names too
    (e.g. edge_colormap).

    Notes
    -----
    Everything related to the deprecated ColorManager API is only kept until
    those deprecations are done, and is marked as such: the deprecated
    attributes, events and constructor arguments, _legacy_style_values,
    _update_encoding_with_legacy_values, setting colors from a
    ColorManager dict, and _legacy_channel_names.
    """

    Style: ClassVar[type[StyleCollection]]
    # old names of renamed channels, e.g. {'border_color': 'edge_color'}.
    # Only kept until the deprecations of the old names are done.
    _legacy_channel_names: ClassVar[dict[str, str]] = {}

    if TYPE_CHECKING:
        # provided by the layer
        events: EmitterGroup
        features: pd.DataFrame
        _overlays: EventedDict[str, Overlay]
        _update_properties: bool

        @property
        def feature_defaults(self) -> pd.DataFrame: ...

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        # subclasses of styled layers are already set up
        if 'Style' not in cls.__dict__:
            return
        constructor_args = []
        for channel in _color_channels(cls.Style):
            old_channel = cls._legacy_channel_names.get(channel)
            attributes = _color_channel_attributes(channel, old_channel)
            for name, attribute in attributes.items():
                if name not in cls.__dict__:
                    setattr(cls, name, attribute)
                    if isinstance(attribute, RenamedProperty):
                        attribute.__set_name__(cls, name)
            constructor_args += [
                name for name in attributes if not name.startswith('current_')
            ]
        features = cls.__dict__.get('features')
        if isinstance(features, property) and features.fset is not None:
            cls.features = features.setter(_refreshing_style(features.fset))
        if '__init__' in cls.__dict__:
            # the first one wraps innermost, so its value is set first
            for name in constructor_args:
                cls.__init__ = deprecated_constructor_arg_by_attr(name)(
                    cls.__init__
                )

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._style = self.Style()
        # values of deprecated attributes (e.g. face_colormap) by channel and
        # encoding type, applied when switching to that type, like they used to.
        # Only kept until the deprecations of the ColorManager API are done.
        self._legacy_style_values: dict[
            tuple[str, ColorEncodingType], dict[str, Any]
        ] = {}
        for channel in self._style._channels:
            getattr(self._style.events, channel).connect(
                self._on_style_change, position='first'
            )
        # circular import
        from napari.components.overlays import ColorBarOverlay

        for channel in _color_channels(self.Style):
            old_channel = self._legacy_channel_names.get(channel)
            self._overlays.update(
                {
                    '_'.join(
                        filter(None, (_prefix(channel), 'colorbar'))
                    ): ColorBarOverlay(style_channel=channel)
                }
            )
            self.events.add(
                **{
                    name: emitter
                    for name, emitter in _color_channel_events(
                        channel, old_channel
                    ).items()
                    if name not in self.events
                }
            )
            if old_channel is not None:
                # only kept until the deprecations of the old names are done
                for old, new in (
                    (old_channel, channel),
                    (f'current_{old_channel}', f'current_{channel}'),
                ):
                    getattr(self.events, new).connect(
                        getattr(self.events, old)
                    )

    @property
    def style(self) -> StyleCollection:
        """StyleCollection: encodings that derive the style of each element from features."""
        return self._style

    @style.setter
    def style(self, style: dict | StyleCollection) -> None:
        self._style.update(style, recurse=False)
        self._style._apply(self.features)

    def _refresh_style(self) -> None:
        """Recalculate the values of all encodings, e.g. after features change."""
        for channel, encoding in zip(
            self.style._channels, self.style._encodings, strict=True
        ):
            # same as an in-place change, which also refreshes the encoding
            getattr(self.style.events, channel)(value=encoding)
            self.style.events(type_name=channel, value=encoding)

    def _on_style_change(self, event: Any) -> None:
        channel = event.type
        # in-place changes (e.g. a new colormap) invalidate the cached values
        event.value._clear()
        event.value._apply(self.features)
        self._on_style_values_change(channel)
        # the current value may also change (e.g. with a new constant)
        names = (
            channel,
            f'current_{channel}',
            *_deprecated_names(
                channel, self._legacy_channel_names.get(channel)
            ),
        )
        for name in names:
            if name in self.events:
                getattr(self.events, name)()

    def _on_style_values_change(self, channel: str) -> None:
        """Called when the values of a channel change, before the layer events.

        Layers that keep their own copy of the values (e.g. Shapes and Tracks,
        for rendering) can override this to update it.
        """

    def refresh_colors(self, update_color_mapping: bool = False) -> None:
        """Recalculate all style values from the current features.

        This is only needed after changing feature values in place (e.g.
        layer.features.loc[0, 'class'] = 'b'), since setting features
        already refreshes the style.

        Parameters
        ----------
        update_color_mapping : bool
            If True, also recalculate how feature values map to colors: the
            contrast limits of quantitative encodings are reset, so they are
            calculated from the feature values, and the categories of nominal
            encodings get new colors from the start of their color cycle, in
            the order they are first used. If False (default), the existing
            categories keep their colors and set contrast limits are kept.
            Note that unset contrast limits are always calculated from the
            current feature values.
        """
        if update_color_mapping:
            for encoding in self.style._encodings:
                # changing an encoding in place also refreshes it
                if isinstance(encoding, QuantitativeColorEncoding):
                    encoding.contrast_limits = None
                elif isinstance(encoding, NominalColorEncoding):
                    encoding.colormap = CategoricalColormap(
                        fallback_color=encoding.colormap.fallback_color.values
                    )
        self._refresh_style()

    def _update_encoding(self, channel: str, **changes: Any) -> ColorEncoding:
        """Returns a new encoding of a channel with the given changes.

        See _update_color_encoding for how changes are applied.
        """
        return _update_color_encoding(
            getattr(self.style, channel),
            self.features,
            self.feature_defaults,
            **changes,
        )

    def _update_encoding_with_legacy_values(
        self, channel: str, **changes: Any
    ) -> ColorEncoding:
        """Like _update_encoding, but also applies the values of deprecated
        attributes that were set for the resulting encoding type.

        Only kept until the deprecations of the ColorManager API are done.
        """
        encoding = self._update_encoding(channel, **changes)
        legacy_values = {
            field: value
            for field, value in self._legacy_style_values.get(
                (channel, encoding.encoding_type), {}
            ).items()
            if field not in changes
        }
        if legacy_values:
            encoding = _update_color_encoding(
                encoding, self.features, self.feature_defaults, **legacy_values
            )
        return encoding

    def _get_colors(
        self, channel: str, indices: IndicesType | slice = slice(None)
    ) -> np.ndarray:
        """Returns the (N, 4) array of colors of a channel for the given elements."""
        encoding = getattr(self.style, channel)
        encoding._apply(self.features)
        colors = encoding._values
        if colors.ndim == 1:
            shape = np.arange(self.features.shape[0])[indices].shape
            # copy, so it is writable like the indexed values
            return np.array(np.broadcast_to(colors, (*shape, 4)))
        return colors[indices]

    def _set_colors(self, channel: str, colors: Any) -> None:
        """Sets the encoding of a channel from colors, a feature name or an encoding."""
        # only kept until the deprecations of the ColorManager API are done
        if isinstance(colors, dict) and 'colors' in colors:
            _warn_deprecated(
                f'Setting {channel} with a ColorManager dict', channel
            )
            self._set_colors_from_color_manager_dict(channel, colors)
            return
        if isinstance(colors, str) and colors in self.features:
            # a feature name used to mean coloring by that feature
            self.style = {
                channel: self._update_encoding_with_legacy_values(
                    channel, feature=colors
                )
            }
            return
        encoding = ColorEncoding.validate(colors)
        if isinstance(encoding, _ManualStyleEncoding):
            # keep the current color for new elements
            encoding.default = _get_current_style_value(
                getattr(self.style, channel), self.feature_defaults
            )
        self.style = {channel: encoding}

    def _set_colors_from_color_manager_dict(
        self, channel: str, colors: dict
    ) -> None:
        """Sets the encoding of a channel from a dict of the ColorManager.

        Only kept until the deprecations of the ColorManager API are done.
        """
        if not (
            isinstance(colors['colors'], str)
            and colors['colors'] in self.features
        ):
            self._set_colors(channel, colors['colors'])
            return
        changes: dict[str, Any] = {'feature': colors['colors']}
        if 'mode' in colors:
            changes['encoding_type'] = _COLOR_MODE_ENCODING_TYPES[
                ColorMode(colors['mode'])
            ]
        self.style = {
            channel: self._update_encoding_with_legacy_values(
                channel, **changes
            )
        }
        # the colormap to use depends on the (possibly guessed) encoding type
        encoding_type = getattr(self.style, channel).encoding_type
        changes = {}
        if encoding_type == ColorEncodingType.NOMINAL:
            changes['colormap'] = colors.get('categorical_colormap')
        elif encoding_type == ColorEncodingType.QUANTITATIVE:
            changes['colormap'] = colors.get('continuous_colormap')
            changes['contrast_limits'] = colors.get('contrast_limits')
        changes = {k: v for k, v in changes.items() if v is not None}
        if changes:
            self.style = {channel: self._update_encoding(channel, **changes)}

    def _set_colors_at(
        self, channel: str, indices: IndicesType, colors: Any
    ) -> None:
        """Sets the colors of a channel for the given elements.

        Like _set_current_color, a constant color becomes manual if needed.
        Colors derived from features are not changed.
        """
        encoding = getattr(self.style, channel)
        if encoding.encoding_type in ColorEncodingType.feature_mapped_types():
            return
        colors = ColorArray.validate(colors)
        if encoding.encoding_type == ColorEncodingType.CONSTANT:
            if np.all(colors == encoding.constant):
                return
            encoding = self._update_encoding(
                channel, encoding_type=ColorEncodingType.MANUAL
            )
            setattr(self.style, channel, encoding)
        array = encoding.array.copy()
        array[indices] = colors
        encoding.array = array

    def _get_current_color(self, channel: str) -> str:
        """Returns the color of a channel for the next added element."""
        color = _get_current_style_value(
            getattr(self.style, channel), self.feature_defaults
        )
        hex_ = rgb_to_hex(color)[0]
        return hex_to_name.get(hex_, hex_)

    def _set_current_color(self, channel: str, color: ColorType) -> None:
        """Sets the color of a channel for the next added and selected elements.

        A constant color is only changed in place if there are no elements,
        otherwise it becomes manual, so that existing elements are not affected.
        """
        encoding = getattr(self.style, channel)
        color = ColorValue.validate(color)
        indices = self._current_style_indices()
        if encoding.encoding_type in ColorEncodingType.feature_mapped_types():
            warnings.warn(
                f'Cannot set the current {channel} because it is derived from '
                f'feature {encoding.feature!r}. Set the feature values instead.',
                UserWarning,
                stacklevel=3,
            )
            return
        if encoding.encoding_type == ColorEncodingType.CONSTANT:
            if np.array_equal(color, encoding.constant):
                return
            if self.features.shape[0] == 0:
                encoding.constant = color
                return
        # a new encoding, so that changing it emits no events until it is set
        encoding = cast(
            'ManualColorEncoding',
            self._update_encoding(
                channel, encoding_type=ColorEncodingType.MANUAL
            ),
        )
        encoding.default = color
        if indices:
            array = encoding.array.copy()
            array[indices] = color
            encoding.array = array
        setattr(self.style, channel, encoding)

    def _current_style_indices(self) -> list[int]:
        """Indices of the elements that follow changes to the current style."""
        # not all styled layers have a selection (e.g. Vectors)
        selected = getattr(self, 'selected_data', ())
        if self._update_properties and len(selected) > 0:
            return list(selected)
        return []

    def _update_current_style(self, indices: list[int]) -> None:
        """Updates the current style to match the given elements, where they agree."""
        for channel, encoding in zip(
            self.style._channels, self.style._encodings, strict=True
        ):
            # only manual encodings store a current value, the others
            # are constant or derived from the (current) features
            if isinstance(encoding, _ManualStyleEncoding):
                values = np.unique(encoding.array[indices], axis=0)
                if len(values) == 1:
                    encoding.default = values[0]
            if f'current_{channel}' in self.events:
                getattr(self.events, f'current_{channel}')()


def _refreshing_style(fset: Callable[[Any, Any], None]) -> Callable:
    """Wraps a features setter, so derived encodings use the new values."""

    @wraps(fset)
    def _fset(self: StyledLayerMixin, value: Any) -> None:
        fset(self, value)
        self._refresh_style()

    return _fset


# The following functions derive the attributes and events of each color
# channel of a styled layer, including the ones of the ColorManager API,
# which was used before style encodings and is now deprecated: those (and the
# color modes below) are only kept until the deprecations are done.

_COLOR_MODES = {
    ColorEncodingType.CONSTANT: ColorMode.DIRECT,
    ColorEncodingType.MANUAL: ColorMode.DIRECT,
    ColorEncodingType.DIRECT: ColorMode.DIRECT,
    ColorEncodingType.NOMINAL: ColorMode.CYCLE,
    ColorEncodingType.QUANTITATIVE: ColorMode.COLORMAP,
}
_COLOR_MODE_ENCODING_TYPES = {
    ColorMode.DIRECT: ColorEncodingType.MANUAL,
    ColorMode.CYCLE: ColorEncodingType.NOMINAL,
    ColorMode.COLORMAP: ColorEncodingType.QUANTITATIVE,
}


def _color_channels(style: type[StyleCollection]) -> list[str]:
    # only color encodings exist for now
    return [
        channel
        for channel, field in style.model_fields.items()
        if field.annotation is ColorEncoding
    ]


def _prefix(channel: str) -> str:
    """The prefix of a color channel, e.g. 'face' for 'face_color'."""
    return channel.removesuffix('color').removesuffix('_')


def _deprecated_names(
    channel: str, old_channel: str | None = None
) -> list[str]:
    """Names of the deprecated ColorManager attributes and events of a channel.

    Only channels named like face_color had them, in the ColorManager API.
    Renamed channels keep their old names (e.g. edge_colormap).
    """
    channel = old_channel or channel
    prefix = _prefix(channel)
    if not prefix:
        return []
    return [
        f'{channel}_mode',
        f'{channel}_cycle',
        f'{prefix}_colormap',
        f'{prefix}_contrast_limits',
    ]


def _deprecation_message(name: str, channel: str) -> str:
    return (
        f'{name} is deprecated since 0.11.0 and will be removed in the '
        f'future. Use layer.style.{channel} instead.'
    )


def _warn_deprecated(name: str, channel: str, extra: str = '') -> None:
    warnings.warn(
        _deprecation_message(name, channel) + extra,
        FutureWarning,
        stacklevel=4,
    )


def _color_channel_events(
    channel: str, old_channel: str | None = None
) -> dict[str, Any]:
    events: dict[str, Any] = {
        channel: Event,
        f'current_{channel}': Event,
        **{
            name: WarningEmitter(
                _deprecation_message(name, channel),
                FutureWarning,
                type_name=name,
            )
            for name in _deprecated_names(channel, old_channel)
        },
    }
    if old_channel is not None:
        for old, new in (
            (old_channel, channel),
            (f'current_{old_channel}', f'current_{channel}'),
        ):
            events[old] = deprecation_warning_event(
                'layer.events',
                old,
                new,
                since_version='0.11.0',
                version='a future version',
            )
    return events


def _color_channel_attributes(
    channel: str, old_channel: str | None = None
) -> dict[str, property]:
    """Collect the attributes that the mixin adds for one color channel.

    The channel gets its own color property and colorbar overlay, plus a
    'current_' alias, and, if the channel was renamed (old_channel), the
    old names as deprecated aliases.
    """
    attributes = {
        channel: property(
            lambda self: self._get_colors(channel),
            lambda self, colors: self._set_colors(channel, colors),
            doc=f'(N, 4) array: {channel} of each element. Can be set to anything '
            f'accepted by style.{channel}, or to a feature name to color by.',
        ),
        f'current_{channel}': property(
            lambda self: self._get_current_color(channel),
            lambda self, color: self._set_current_color(channel, color),
            doc=f'str: {channel} of the next added element or the selected element(s).',
        ),
    }
    if old_channel is not None:
        for old, new in (
            (old_channel, channel),
            (f'current_{old_channel}', f'current_{channel}'),
        ):
            attributes[old] = RenamedProperty(
                new_name=new, since_version='0.11.0'
            )
    if not _deprecated_names(channel, old_channel):
        return attributes
    mode, cycle, colormap, contrast_limits = _deprecated_names(
        channel, old_channel
    )

    def get_mode(self: StyledLayerMixin) -> str:
        _warn_deprecated(mode, channel)
        return str(_COLOR_MODES[getattr(self.style, channel).encoding_type])

    def set_mode(self: StyledLayerMixin, value: str | ColorMode) -> None:
        _warn_deprecated(mode, channel)
        value = ColorMode(value)
        if _COLOR_MODES[getattr(self.style, channel).encoding_type] != value:
            self.style = {
                channel: self._update_encoding_with_legacy_values(
                    channel, encoding_type=_COLOR_MODE_ENCODING_TYPES[value]
                )
            }

    def encoding_field(
        name: str,
        encoding_type: ColorEncodingType,
        field: str,
        default: Any,
        to_legacy: Callable[[Any], Any] = lambda value: value,
    ) -> property:
        def fget(self: StyledLayerMixin) -> Any:
            _warn_deprecated(name, channel)
            encoding = getattr(self.style, channel)
            if encoding.encoding_type != encoding_type:
                return default
            return to_legacy(getattr(encoding, field))

        def fset(self: StyledLayerMixin, value: Any) -> None:
            _warn_deprecated(name, channel)
            self._legacy_style_values.setdefault((channel, encoding_type), {})[
                field
            ] = value
            if getattr(self.style, channel).encoding_type == encoding_type:
                self.style = {
                    channel: self._update_encoding(channel, **{field: value})
                }

        return property(fget, fset, doc=_deprecation_message(name, channel))

    return {
        **attributes,
        mode: property(
            get_mode, set_mode, doc=_deprecation_message(mode, channel)
        ),
        cycle: encoding_field(
            cycle,
            ColorEncodingType.NOMINAL,
            'colormap',
            ColorArray.validate(DEFAULT_COLOR_CYCLE),
            lambda colormap: colormap.fallback_color.values,
        ),
        colormap: encoding_field(
            colormap,
            ColorEncodingType.QUANTITATIVE,
            'colormap',
            ensure_colormap('viridis'),
        ),
        contrast_limits: encoding_field(
            contrast_limits,
            ColorEncodingType.QUANTITATIVE,
            'contrast_limits',
            None,
        ),
    }
