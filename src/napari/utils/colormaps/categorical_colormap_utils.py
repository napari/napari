from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Self, TypeAlias

import numpy as np
import numpy.typing as npt
from pydantic_core import core_schema

from napari.utils.color import ColorValueParam

if TYPE_CHECKING:
    from collections.abc import Hashable, Mapping

    from pydantic import GetCoreSchemaHandler


@dataclass(eq=False)
class ColorCycle:
    """A dataclass to hold a color cycle for the fallback_colors
    in the CategoricalColormap

    Attributes
    ----------
    values : np.ndarray
        The (Nx4) color array of all colors contained in the color cycle.
    current_index : int
        The index of the current color within the values array.
    """

    values: np.ndarray
    current_index: int = 0

    @classmethod
    def __get_pydantic_core_schema__(
        cls, source_type: Any, handler: GetCoreSchemaHandler
    ) -> core_schema.CoreSchema:
        validate = core_schema.no_info_plain_validator_function(
            cls.validate_type
        )
        json_serialize = core_schema.plain_serializer_function_ser_schema(
            lambda v: {
                'values': v.values.tolist()
                if isinstance(v.values, np.ndarray)
                else v,
                'current_index': v.current_index,
            },
            when_used='json',
        )
        return core_schema.json_or_python_schema(
            json_schema=validate,
            python_schema=validate,
            serialization=json_serialize,
        )

    @classmethod
    def validate_type(cls, val: ValidColorCycleArg) -> ColorCycle:
        # turn a generic dict into object
        if isinstance(val, dict):
            return _coerce_colorcycle_from_dict(val)
        if isinstance(val, ColorCycle):
            return val

        return _coerce_colorcycle_from_colors(val)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, ColorCycle):
            eq = np.array_equal(self.values, other.values)
        else:
            eq = False
        return eq

    def __next__(self) -> np.ndarray:
        val = self.current_color()
        self.current_index += 1
        self.current_index %= len(self.values)
        return val

    def __iter__(self) -> Self:
        return self

    def current_color(self) -> np.ndarray:
        return self.values[self.current_index]


# inputs accepted by ColorCycle.validate_type, defined after the class so its
# name can be used directly instead of as a quoted forward reference
ValidColorCycleArg: TypeAlias = (
    ColorCycle
    | dict[str, Any]
    | str
    | list[ColorValueParam]
    | npt.NDArray[np.floating | np.integer | np.str_]
)


def _coerce_colorcycle_from_dict(val: dict[str, Any]) -> ColorCycle:
    # avoid circular import
    from napari.layers.utils.color_transformations import (
        transform_color,
    )

    # validate values
    color_values = val.get('values')
    if color_values is None:
        raise ValueError('ColorCycle requires a values argument')

    transformed_color_values = transform_color(color_values)

    current_index = val.get('current_index', 0)
    if not isinstance(current_index, int):
        raise TypeError('ColorCycle current_index must be an integer')
    if current_index > len(transformed_color_values) - 1:
        raise ValueError('ColorCycle current_index must be < len(values)')

    return ColorCycle(
        values=transformed_color_values,
        current_index=current_index,
    )


def _coerce_colorcycle_from_colors(
    val: str | list | np.ndarray,
) -> ColorCycle:
    # avoid circular import
    from napari.layers.utils.color_transformations import (
        transform_color_cycle,
    )

    if isinstance(val, str):
        val = [val]

    transformed_color_values = transform_color_cycle(
        color_cycle=val,
        elem_name='color_cycle',
        default='white',
    )
    return ColorCycle(values=transformed_color_values)


def compare_colormap_dicts(
    cmap_1: Mapping[Hashable, npt.ArrayLike],
    cmap_2: Mapping[Hashable, npt.ArrayLike],
) -> bool:
    if len(cmap_1) != len(cmap_2):
        return False
    for k, v in cmap_1.items():
        if k not in cmap_2:
            return False
        if not np.allclose(v, cmap_2[k]):
            return False
    return True
