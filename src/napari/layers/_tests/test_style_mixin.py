import numpy as np
import pytest

from napari._tests.utils import assert_colors_equal
from napari.layers._tests._styled_layer import (
    RenamedStyledLayer,
    StyledLayer,
)
from napari.layers.utils.color_encoding import (
    ConstantColorEncoding,
    ManualColorEncoding,
    QuantitativeColorEncoding,
)

FEATURES = {'value': [0.0, 1.0, 2.0], 'kind': ['a', 'b', 'a']}


def test_attributes_events_and_overlays_are_derived_from_the_style():
    layer = StyledLayer()

    for name in ('face_color', 'current_face_color', 'color', 'current_color'):
        assert isinstance(getattr(StyledLayer, name), property)
        assert name in layer.events
    for name in (
        'face_color_mode',
        'face_color_cycle',
        'face_colormap',
        'face_contrast_limits',
    ):
        assert isinstance(getattr(StyledLayer, name), property)
        assert name in layer.events
    # only channels like face_color had the deprecated ColorManager API
    assert not hasattr(StyledLayer, 'color_mode')
    assert {'face_colorbar', 'colorbar'} <= set(layer._overlays)


def test_constructor_args_are_derived_from_the_style():
    args = StyledLayer.__init__._deprecated_constructor_args

    assert args[0] == 'face_color'
    assert 'current_face_color' not in args

    layer = StyledLayer(features=FEATURES, face_color='value')

    assert isinstance(layer.style.face_color, QuantitativeColorEncoding)


def test_colors_of_all_elements():
    layer = StyledLayer(features=FEATURES)

    assert_colors_equal(layer.face_color, ['white'] * 3)

    layer.face_color = ['red', 'green', 'blue']

    assert isinstance(layer.style.face_color, ManualColorEncoding)
    assert_colors_equal(layer.face_color, ['red', 'green', 'blue'])


def test_in_place_encoding_changes_emit_and_refresh():
    layer = StyledLayer(
        features=FEATURES,
        style={'face_color': {'feature': 'value', 'colormap': 'gray'}},
    )
    events = []
    layer.events.face_color.connect(events.append)

    layer.style.face_color.colormap = 'red'

    assert len(events) == 1
    assert_colors_equal(layer.face_color[-1], 'red')


def test_style_changes_emit_the_current_color():
    layer = StyledLayer()
    events = []
    layer.events.current_face_color.connect(events.append)

    layer.face_color = 'red'

    assert len(events) == 1
    assert layer.current_face_color == 'red'

    layer = StyledLayer(features=FEATURES)
    layer.events.current_face_color.connect(events.append)

    layer.current_face_color = 'blue'

    assert len(events) == 2


def test_setting_features_refreshes_the_colors():
    layer = StyledLayer(
        features=FEATURES,
        style={'face_color': {'feature': 'value', 'colormap': 'gray'}},
    )

    layer.features = {'value': [2.0, 1.0, 0.0]}

    np.testing.assert_allclose(layer.face_color[:, 0], [1, 0.5, 0])


def test_refresh_colors_after_in_place_feature_changes():
    layer = StyledLayer(
        features=FEATURES,
        style={'face_color': {'feature': 'value', 'colormap': 'gray'}},
    )

    layer.features.loc[0, 'value'] = 2.0
    layer.refresh_colors()

    # the values are now 2, 1, 2, so the contrast limits are (1, 2)
    np.testing.assert_allclose(layer.face_color[:, 0], [1, 0, 1])


def test_refresh_colors_keeps_the_color_mapping():
    layer = StyledLayer(features=FEATURES)
    layer.style.face_color = {
        'feature': 'kind',
        'colormap': ['red', 'blue', 'green'],
    }
    colors = layer.face_color.copy()

    layer.features.loc[:, 'kind'] = ['c', 'b', 'a']
    layer.refresh_colors()

    # a and b keep their colors, and the new category c gets the next one
    assert_colors_equal(layer.face_color, ['green', 'blue', 'red'])
    assert_colors_equal(colors, ['red', 'blue', 'red'])


def test_refresh_colors_updates_the_color_mapping():
    layer = StyledLayer(features=FEATURES)
    layer.style.face_color = {
        'feature': 'kind',
        'colormap': ['red', 'blue', 'green'],
    }

    layer.features.loc[:, 'kind'] = ['c', 'b', 'a']
    layer.refresh_colors(update_color_mapping=True)

    # categories get colors again from the start of the cycle
    assert_colors_equal(layer.face_color, ['red', 'blue', 'green'])

    layer.style.face_color = {
        'feature': 'value',
        'colormap': 'gray',
        'contrast_limits': (0, 4),
    }
    layer.refresh_colors(update_color_mapping=True)

    assert layer.style.face_color.contrast_limits is None
    np.testing.assert_allclose(layer.face_color[:, 0], [0, 0.5, 1])


def test_current_color_of_constant_encodings():
    empty = StyledLayer()
    empty.current_face_color = 'red'
    assert isinstance(empty.style.face_color, ConstantColorEncoding)
    assert empty.current_face_color == 'red'

    # existing elements keep their color
    layer = StyledLayer(features=FEATURES)
    layer.current_face_color = 'red'
    assert isinstance(layer.style.face_color, ManualColorEncoding)
    assert_colors_equal(layer.face_color, ['white'] * 3)
    assert layer.current_face_color == 'red'


def test_current_color_of_feature_mapped_encodings_cannot_be_set():
    layer = StyledLayer(features=FEATURES, face_color='value')

    with pytest.warns(UserWarning, match='derived from feature'):
        layer.current_face_color = 'red'


def test_deprecated_attributes():
    layer = StyledLayer(features=FEATURES, face_color='value')

    with pytest.warns(FutureWarning, match='face_colormap is deprecated'):
        layer.face_colormap = 'gray'
    assert layer.style.face_color.colormap.name == 'gray'
    with pytest.warns(FutureWarning, match='face_color_mode is deprecated'):
        assert layer.face_color_mode == 'colormap'


def test_deprecated_values_apply_when_switching_to_their_type():
    layer = StyledLayer(features=FEATURES)

    # the color cycle is not used by the constant encoding, but remembered
    with pytest.warns(FutureWarning, match='face_color_cycle is deprecated'):
        layer.face_color_cycle = ['red', 'blue']
    layer.face_color = 'kind'

    assert_colors_equal(layer.face_color, ['red', 'blue', 'red'])


def test_deprecated_events_warn_when_connected():
    layer = StyledLayer()

    with pytest.warns(FutureWarning, match='face_colormap is deprecated'):
        layer.events.face_colormap.connect(lambda event: None)


def test_style_dump_makes_an_independent_layer():
    layer = StyledLayer(features=FEATURES)
    layer.face_color = ['red', 'green', 'blue']

    state = layer.style.model_dump()
    new_layer = StyledLayer(features=FEATURES, style=state)

    assert new_layer.style.face_color == layer.style.face_color
    assert new_layer.style.face_color is not layer.style.face_color
    layer.style.face_color.array[0] = [0, 0, 0, 1]
    assert_colors_equal(new_layer.face_color[0], 'red')


def test_renamed_channels_have_deprecated_aliases():
    with pytest.warns(FutureWarning, match='edge_color'):
        layer = RenamedStyledLayer(features=FEATURES, edge_color='blue')
    assert_colors_equal(layer.border_color, ['blue'] * 3)

    with pytest.warns(FutureWarning, match='edge_color'):
        assert_colors_equal(layer.edge_color, ['blue'] * 3)
    with pytest.warns(FutureWarning, match='current_edge_color'):
        layer.current_edge_color = 'red'
    assert layer.current_border_color == 'red'

    emitted = []
    with pytest.warns(FutureWarning, match='edge_color'):
        layer.events.edge_color.connect(emitted.append)
    layer.border_color = 'green'
    assert emitted


def test_renamed_channels_keep_the_old_deprecated_colormanager_names():
    layer = RenamedStyledLayer(features=FEATURES)

    assert not hasattr(RenamedStyledLayer, 'border_colormap')
    with pytest.warns(FutureWarning, match='edge_colormap is deprecated'):
        layer.edge_colormap = 'gray'
    assert 'edge_colormap' in layer.events
    layer.border_color = 'value'
    assert layer.style.border_color.colormap.name == 'gray'
