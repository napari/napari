"""A minimal styled layer, to test the StyledLayerMixin without a real layer."""

from typing import Any

import pandas as pd

from napari.layers.style_mixin import StyledLayerMixin
from napari.layers.utils.color_encoding import (
    ColorEncoding,
    ConstantColorEncoding,
)
from napari.layers.utils.layer_utils import _FeatureTable
from napari.layers.utils.style_encoding import StyleCollection
from napari.utils.events import EmitterGroup, Event
from napari.utils.events.containers import EventedDict


class _LayerBase:
    """The parts of a Layer that the StyledLayerMixin relies on."""

    def __init__(self) -> None:
        self.events = EmitterGroup(source=self, features=Event)
        self._overlays = EventedDict()
        self._update_properties = True


class StyledLayer(StyledLayerMixin, _LayerBase):
    """Simple mock StyledLayer to test the behavior."""

    class Style(StyleCollection):
        face_color: ColorEncoding = ConstantColorEncoding(constant='white')
        # a channel without a prefix, like in Tracks
        color: ColorEncoding = ConstantColorEncoding(constant='red')

    def __init__(
        self,
        features: Any = None,
        style: dict | None = None,
    ) -> None:
        super().__init__()
        self._feature_table = _FeatureTable(features)
        self._style._apply(self.features)
        if style is not None:
            self.style = style

    @property
    def features(self) -> pd.DataFrame:
        return self._feature_table.values

    @features.setter
    def features(self, features: Any) -> None:
        self._feature_table.set_values(
            features, num_data=self.features.shape[0]
        )
        self.events.features()

    @property
    def feature_defaults(self) -> pd.DataFrame:
        return self._feature_table.defaults


class RenamedStyledLayer(StyledLayer):
    """A StyledLayer with renamed channels (like it will be for e.g Vectors)"""

    _legacy_channel_names = {'border_color': 'edge_color'}

    class Style(StyleCollection):
        border_color: ColorEncoding = ConstantColorEncoding(constant='white')

    def __init__(
        self, features: Any = None, style: dict | None = None
    ) -> None:
        super().__init__(features=features, style=style)
