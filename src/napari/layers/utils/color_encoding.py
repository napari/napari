from __future__ import annotations

import warnings
from enum import StrEnum, auto
from functools import cache
from typing import (
    Any,
    Literal,
    Protocol,
    Union,
    runtime_checkable,
)

import numpy as np
from pydantic import Field, GetCoreSchemaHandler, TypeAdapter, field_validator
from pydantic_core import CoreSchema, core_schema

from napari.layers.utils.color_transformations import ColorType
from napari.layers.utils.style_encoding import (
    StyleEncoding,
    _ConstantStyleEncoding,
    _DerivedStyleEncoding,
    _ManualStyleEncoding,
)
from napari.utils import Colormap
from napari.utils.color import ColorArray, ColorValue
from napari.utils.colormaps import ValidColormapArg, ensure_colormap
from napari.utils.colormaps.categorical_colormap import CategoricalColormap

"""The default color to use, which may also be used a safe fallback color."""
DEFAULT_COLOR = ColorValue.validate('cyan')

"""The default color cycle of the deprecated ColorManager API."""
DEFAULT_COLOR_CYCLE = ['magenta', 'lime']


class ColorEncodingType(StrEnum):
    """
    All available types of color encoding.

    CONSTANT maps to a single exact color
    MANUAL maps to a given exact array of colors, one per element
    DIRECT maps a feature with ColorValue-like elements directly to colors
    NOMINAL maps a feature to colors based on a categorical colormap
    QUANTITATIVE maps a feature to colors based on a continuous colormap
    """

    CONSTANT = auto()
    MANUAL = auto()
    DIRECT = auto()
    NOMINAL = auto()
    QUANTITATIVE = auto()

    @classmethod
    def feature_mapped_types(cls) -> set[ColorEncodingType]:
        return {cls.DIRECT, cls.NOMINAL, cls.QUANTITATIVE}


@runtime_checkable
class ColorEncoding(StyleEncoding[ColorValue, ColorArray], Protocol):
    """Encodes colors from features."""

    @property
    def encoding_type(self) -> ColorEncodingType:
        """The type of this encoding, used to change it into another type."""

    @classmethod
    def __get_pydantic_core_schema__(
        cls, source: Any, handler: GetCoreSchemaHandler, /
    ) -> CoreSchema:
        return core_schema.no_info_after_validator_function(
            cls.validate, core_schema.any_schema()
        )

    @classmethod
    def validate(
        cls, value: Union[ColorEncoding, dict, str, ColorType]
    ) -> ColorEncoding:
        """Validates and coerces a value to a ColorEncoding.

        Parameters
        ----------
        value : ColorEncodingArgument
            The value to validate and coerce.
            If this is already a ColorEncoding, it is returned as is.
            If this is a dict, then it should represent one of the built-in color encodings.
            If this a string, then a DirectColorEncoding is returned.
            If this a single color, a ConstantColorEncoding is returned.
            If this is a sequence of colors, a ManualColorEncoding is returned.

        Returns
        -------
        ColorEncoding

        Raises
        ------
        TypeError
            If the value is not a supported type.
        ValidationError
            If the value cannot be parsed into a ColorEncoding.
        """
        if isinstance(value, ColorEncoding):
            return value
        if isinstance(value, dict):
            return TypeAdapter(
                Union[
                    ConstantColorEncoding,
                    ManualColorEncoding,
                    DirectColorEncoding,
                    NominalColorEncoding,
                    QuantitativeColorEncoding,
                ]
            ).validate_python(
                value,
            )
        try:
            color_array = ColorArray.validate(value)
        except (ValueError, AttributeError, KeyError) as e:
            raise TypeError(
                'value should be a ColorEncoding, a dict, a color, or a sequence of colors'
            ) from e
        if color_array.shape[0] == 1:
            return ConstantColorEncoding(constant=value)
        return ManualColorEncoding(array=color_array, default=DEFAULT_COLOR)


class ConstantColorEncoding(_ConstantStyleEncoding[ColorValue, ColorArray]):
    """Encodes color values from a single constant color.

    Attributes
    ----------
    constant : ColorValue
        The constant color RGBA value.
    """

    encoding_type: Literal[ColorEncodingType.CONSTANT] = (
        ColorEncodingType.CONSTANT
    )
    constant: ColorValue


class ManualColorEncoding(_ManualStyleEncoding[ColorValue, ColorArray]):
    """Encodes color values manually in an array attribute.

    Attributes
    ----------
    array : ColorArray
        The array of color values. Can be written to directly to make
        persistent updates.
    default : ColorValue
        The default color value.
    """

    encoding_type: Literal[ColorEncodingType.MANUAL] = ColorEncodingType.MANUAL
    array: ColorArray
    default: ColorValue = Field(default_factory=lambda: DEFAULT_COLOR)


class DirectColorEncoding(_DerivedStyleEncoding[ColorValue, ColorArray]):
    """Encodes color values directly from a feature column.

    Attributes
    ----------
    feature : str
        The name of the feature that contains the desired color values.
    fallback : ColorArray
        The safe constant fallback color to use if the feature column
        does not contain valid color values.
    """

    encoding_type: Literal[ColorEncodingType.DIRECT] = ColorEncodingType.DIRECT
    feature: str
    fallback: ColorValue = Field(default_factory=lambda: DEFAULT_COLOR)

    def __call__(self, features: Any) -> ColorArray:
        # A column-like may be a series or have an object dtype (e.g. color names),
        # neither of which transform_color handles, so convert to a list.
        return ColorArray.validate(list(features[self.feature]))


class NominalColorEncoding(_DerivedStyleEncoding[ColorValue, ColorArray]):
    """Encodes color values from a nominal feature whose values are mapped to colors.

    Attributes
    ----------
    feature : str
        The name of the feature that contains the nominal values to be mapped to colors.
    colormap : CategoricalColormap
        Maps the feature values to colors.
    fallback : ColorValue
        The safe constant fallback color to use if mapping the feature values to
        colors fails.
    """

    encoding_type: Literal[ColorEncodingType.NOMINAL] = (
        ColorEncodingType.NOMINAL
    )
    feature: str
    colormap: CategoricalColormap
    fallback: ColorValue = Field(default_factory=lambda: DEFAULT_COLOR)

    def __call__(self, features: Any) -> ColorArray:
        # map is not expecting some column-likes (e.g. pandas.Series), so ensure
        # this is a numpy array first.
        values = np.asarray(features[self.feature])
        return ColorArray(self.colormap.map(values))


class QuantitativeColorEncoding(_DerivedStyleEncoding[ColorValue, ColorArray]):
    """Encodes color values from a quantitative feature whose values are mapped to colors.

    Attributes
    ----------
    feature : str
        The name of the feature that contains the nominal values to be mapped to colors.
    colormap : Colormap
        Maps feature values to colors.
    contrast_limits : Optional[Tuple[float, float]]
        The (min, max) feature values that should respectively map to the first and last
        colors in the colormap. If None, then this will attempt to calculate these values
        from the feature values each time this generates color values. If that attempt
        fails, these are effectively (0, 1).
    fallback : ColorValue
        The safe constant fallback color to use if mapping the feature values to
        colors fails.
    """

    encoding_type: Literal[ColorEncodingType.QUANTITATIVE] = (
        ColorEncodingType.QUANTITATIVE
    )
    feature: str
    colormap: Colormap
    contrast_limits: tuple[float, float] | None = None
    fallback: ColorValue = Field(default_factory=lambda: DEFAULT_COLOR)

    def __call__(self, features: Any) -> ColorArray:
        # convert to support categorical dtypes (e.g. from property_choices)
        values = np.asarray(features[self.feature])
        contrast_limits = self.contrast_limits or _calculate_contrast_limits(
            values
        )
        if contrast_limits is not None:
            values = np.interp(values, contrast_limits, (0, 1))
        return ColorArray(self.colormap.map(values))

    @field_validator('colormap', mode='before')
    @classmethod
    def _check_colormap(cls, colormap: ValidColormapArg) -> Colormap:
        # a ValueError, unlike a TypeError, lets pydantic try the other
        # encodings when validating a union of them (e.g. a dict of colors)
        try:
            return ensure_colormap(colormap)
        except TypeError as e:
            raise ValueError(str(e)) from e

    @field_validator('contrast_limits', mode='before')
    @classmethod
    def _check_contrast_limits(
        cls, contrast_limits: tuple[float, float] | None
    ) -> tuple[float, float] | None:
        if (contrast_limits is not None) and (
            contrast_limits[0] >= contrast_limits[1]
        ):
            raise ValueError(
                'contrast_limits must be a strictly increasing pair of values'
            )
        return contrast_limits


def _calculate_contrast_limits(
    values: np.ndarray,
) -> tuple[float, float] | None:
    contrast_limits = None
    if values.size > 0:
        min_value = np.min(values)
        max_value = np.max(values)
        # Use < instead of != to handle nans.
        if min_value < max_value:
            contrast_limits = (min_value, max_value)
    return contrast_limits


_BuiltinColorEncoding = Union[
    ConstantColorEncoding,
    ManualColorEncoding,
    DirectColorEncoding,
    NominalColorEncoding,
    QuantitativeColorEncoding,
]

_COLOR_ENCODING_CLASSES: dict[
    ColorEncodingType, type[_BuiltinColorEncoding]
] = {
    ColorEncodingType.CONSTANT: ConstantColorEncoding,
    ColorEncodingType.MANUAL: ManualColorEncoding,
    ColorEncodingType.DIRECT: DirectColorEncoding,
    ColorEncodingType.NOMINAL: NominalColorEncoding,
    ColorEncodingType.QUANTITATIVE: QuantitativeColorEncoding,
}


def _guess_color_encoding_type(
    features: Any, feature: str, *, warn: bool = True
) -> ColorEncodingType:
    """Guesses whether a feature should be mapped to colors as nominal or quantitative.

    If ``warn`` is True, this warns when guessing that integers are nominal.
    """
    # avoid circular import
    from napari.layers.utils.color_manager_utils import guess_continuous

    with warnings.catch_warnings():
        if not warn:
            warnings.simplefilter('ignore', RuntimeWarning)
        continuous = guess_continuous(np.asarray(features[feature]), feature)
    if continuous:
        return ColorEncodingType.QUANTITATIVE
    return ColorEncodingType.NOMINAL


def _patch_color_encoding(
    encoding: ColorEncoding,
    features: Any,
    feature_defaults: Any,
    /,
    **changes: Any,
) -> ColorEncoding:
    """Returns a new color encoding with the given field changes applied.

    This is the single place that defines how to move between encoding types,
    so that the GUI and the API (including deprecated attributes) behave the same.
    Fields that are not given are kept if the encoding type does not change,
    otherwise they are filled with defaults derived from the previous encoding
    and the features (e.g. its current color becomes the new fallback color).

    Parameters
    ----------
    encoding : ColorEncoding
        The encoding to start from. It is not modified.
    features : Dataframe-like
        The layer features table.
    feature_defaults : Dataframe-like
        The layer feature defaults, used to derive the current color.
    **changes
        Field values of the new encoding. If ``encoding_type`` is not given,
        it is kept, unless a ``feature`` is given for an encoding that is not
        mapped from features, in which case it is guessed from the feature values.

    Returns
    -------
    ColorEncoding

    Raises
    ------
    ValueError
        If a feature mapped encoding is requested, but there are no features.
    TypeError
        If a quantitative encoding is requested for a non-numeric feature,
        or a direct encoding for a feature without color values.
    """
    # avoid circular import
    from napari.layers.utils.style_encoding import _get_current_style_value

    feature_mapped = ColorEncodingType.feature_mapped_types()
    old_type = encoding.encoding_type
    new_type = changes.pop('encoding_type', None)
    if (
        new_type is None
        and 'feature' in changes
        and old_type not in feature_mapped
    ):
        new_type = _guess_color_encoding_type(features, changes['feature'])
    new_type = ColorEncodingType(new_type or old_type)
    cls = _COLOR_ENCODING_CLASSES[new_type]

    if new_type == old_type:
        fields = {name: getattr(encoding, name) for name in cls.model_fields}
        if changes.get('feature', fields.get('feature')) != fields.get(
            'feature'
        ):
            # these depend on the values of the previous feature
            fields.pop('contrast_limits', None)
            if isinstance(fields.get('colormap'), CategoricalColormap):
                del fields['colormap']
    else:
        # only the feature is meaningful across types, e.g. a nominal colormap
        # cannot be used as a quantitative one
        fields = {'feature': getattr(encoding, 'feature', None)}
    fields.update(changes)
    fields = {
        k: v
        for k, v in fields.items()
        if k in cls.model_fields and k != 'encoding_type' and v is not None
    }

    current = _get_current_style_value(encoding, feature_defaults)
    if new_type == ColorEncodingType.CONSTANT:
        fields.setdefault('constant', current)
    elif new_type == ColorEncodingType.MANUAL:
        n_rows = features.shape[0]
        values = np.atleast_2d(encoding._values)
        if len(values) != n_rows:
            values = np.broadcast_to(current, (n_rows, 4))
        fields.setdefault('array', values.copy())
        fields.setdefault('default', current)
    else:
        if 'feature' not in fields:
            fields['feature'] = _default_feature(features, new_type)
        fields.setdefault('fallback', current)
        if new_type == ColorEncodingType.QUANTITATIVE:
            if not np.issubdtype(
                np.asarray(features[fields['feature']]).dtype, np.number
            ):
                raise TypeError(
                    f'A {new_type} color encoding requires a numeric feature, '
                    f'but {fields["feature"]!r} is not.'
                )
            fields.setdefault('colormap', 'viridis')
        elif new_type == ColorEncodingType.DIRECT:
            values = (features if features.shape[0] > 0 else feature_defaults)[
                fields['feature']
            ]
            try:
                ColorArray.validate(list(values))
            except ValueError as e:
                raise TypeError(
                    f'A {new_type} color encoding requires a feature with color '
                    f'values, but {fields["feature"]!r} is not.'
                ) from e
        elif new_type == ColorEncodingType.NOMINAL:
            fields.setdefault('colormap', _default_color_cycle())
    return cls(**fields)


def _default_feature(features: Any, encoding_type: ColorEncodingType) -> str:
    """Returns the first feature guessed to be of the given encoding type,
    or the first feature if there is none."""
    if features.shape[1] == 0:
        raise ValueError(
            f'A {encoding_type} color encoding requires at least one feature.'
        )
    for column in features.columns:
        if (
            _guess_color_encoding_type(features, column, warn=False)
            == encoding_type
        ):
            return str(column)
    return str(features.columns[0])


@cache
def _default_color_cycle() -> np.ndarray:
    """Returns the colors of the default labels colormap, without background."""
    # slow to import, so only when needed
    from napari.utils.colormaps.colormap_utils import label_colormap

    # the same colors as the labels 1-49 of a Labels layer
    colors = label_colormap(49, seed=0.5).colors[1:]
    # cached, so it must not be modified
    colors.setflags(write=False)
    return colors
