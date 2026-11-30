from collections.abc import Hashable
from typing import Any, TypeAlias

import numpy as np
import numpy.typing as npt
from pydantic import Field, field_serializer, model_validator

from napari.utils.color import ColorValue, ColorValueParam
from napari.utils.colormaps.categorical_colormap_utils import (
    ColorCycle,
    compare_colormap_dicts,
)
from napari.utils.colormaps.standardize_color import transform_color
from napari.utils.events import EventedModel


class CategoricalColormap(EventedModel):
    """Colormap that relates categorical values to colors.

    Parameters
    ----------
    colormap : Dict[Any, np.ndarray]
        The mapping between categorical property values and color.
    fallback_color : ColorCycle
        The color to be used in the case that a value is mapped that is not
        in colormap. This can be given as any ColorType and it will be converted
        to a ColorCycle. An array of the values contained in the
        ColorCycle.cycle is stored in ColorCycle.values.
        The default value is a cycle of all white.
    """

    colormap: dict[Any, ColorValue] = Field(default_factory=dict)
    fallback_color: ColorCycle = Field(
        default_factory=lambda: ColorCycle.validate_type('white')
    )

    def map(self, color_properties: list | np.ndarray) -> np.ndarray:
        """Map an array of values to an array of colors
        Parameters
        ----------
        color_properties : Union[list, np.ndarray]
            The property values to be converted to colors.
        Returns
        -------
        colors : np.ndarray
            An Nx4 color array where N is the number of property values provided.
        """
        if isinstance(color_properties, list | np.ndarray):
            color_properties = np.asarray(color_properties)
        else:
            color_properties = np.asarray([color_properties])

        # add properties if they are not in the colormap
        color_cycle_keys = [*self.colormap]
        props_in_map = np.isin(color_properties, color_cycle_keys)
        if not np.all(props_in_map):
            new_prop_values = color_properties[np.logical_not(props_in_map)]
            indices_to_add = np.unique(new_prop_values, return_index=True)[1]
            props_to_add = [
                new_prop_values[index]
                for index in sorted(int(x) for x in indices_to_add)
            ]
            for prop in props_to_add:
                new_color = next(self.fallback_color)
                self.colormap[prop] = ColorValue(new_color)
        # map the colors
        colors = np.array([self.colormap[x] for x in color_properties])
        return colors

    @model_validator(mode='before')
    @classmethod
    def _validate_args(cls, values: Any) -> dict[str, Any]:
        if isinstance(values, dict):
            if ('colormap' in values) or ('fallback_color' in values):
                if 'colormap' in values:
                    colormap = {
                        k: transform_color(v)[0]
                        for k, v in values['colormap'].items()
                    }
                else:
                    colormap = {}
                fallback_color = values.get('fallback_color', 'white')
            else:
                colormap = {
                    k: transform_color(v)[0] for k, v in values.items()
                }
                fallback_color = 'white'
        elif isinstance(values, list | np.ndarray):
            colormap = {}
            fallback_color = values
            values = {}
        else:
            raise ValueError(  # noqa: TRY004
                f'Invalid input type for CategoricalColormap: {type(values)}'
            )

        values['colormap'] = colormap
        values['fallback_color'] = fallback_color

        return values

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, CategoricalColormap)
            and compare_colormap_dicts(self.colormap, other.colormap)
            and np.allclose(
                self.fallback_color.values, other.fallback_color.values
            )
        )

    @field_serializer('colormap', when_used='json')
    def _serialize_colormap(
        self, colormap: dict[Hashable, ColorValue]
    ) -> dict[Hashable, list[float]]:
        return {
            k: v.tolist() if isinstance(v, np.ndarray) else v
            for k, v in colormap.items()
        }

    @field_serializer('fallback_color', when_used='json')
    def _serialize_fallback_color(
        self, fallback_color: ColorCycle
    ) -> dict[str, Any]:
        return {
            'values': fallback_color.values.tolist()
            if isinstance(fallback_color.values, np.ndarray)
            else fallback_color.values,
        }


# inputs accepted for a CategoricalColormap, defined after the class it uses
# (see ValidColorCycleArg in categorical_colormap_utils for why)
ValidCategoricalColormapArg: TypeAlias = (
    CategoricalColormap
    | dict[Any, Any]
    | list[ColorValueParam]
    | npt.NDArray[np.floating | np.integer | np.str_]
)
