import numpy as np
import pandas as pd
import pytest
from vispy.color import get_colormap

from napari._tests.utils import (
    assert_colors_equal,
    check_layer_world_data_extent,
)
from napari.components.dims import Dims
from napari.layers import Vectors
from napari.layers.vectors._vectors_constants import VectorsProjectionMode
from napari.utils._test_utils import (
    validate_all_params_in_docstring,
    validate_kwargs_sorted,
)
from napari.utils.colormaps.standardize_color import transform_color

_legacy_color_api = pytest.mark.filterwarnings(
    'ignore:.*is deprecated since 0.11.0:FutureWarning'
)


# Set random seed for testing
np.random.seed(0)


def test_random_vectors():
    """Test instantiating Vectors layer with random coordinate-like 2D data."""
    shape = (10, 2, 2)
    np.random.seed(0)
    data = np.random.random(shape)
    data[:, 0, :] = 20 * data[:, 0, :]
    layer = Vectors(data)
    np.testing.assert_array_equal(layer.data, data)
    assert layer.data.shape == shape
    assert layer.ndim == shape[2]
    assert layer._view_data.shape[2] == 2


def test_random_vectors_image():
    """Test instantiating Vectors layer with random image-like 2D data."""
    shape = (20, 10, 2)
    np.random.seed(0)
    data = np.random.random(shape)
    layer = Vectors(data)
    assert layer.data.shape == (20 * 10, 2, 2)
    assert layer.ndim == 2
    assert layer._view_data.shape[2] == 2


def test_sparse_vectors_image_coordinates():
    """Test if vector images are correctly converted to coordinates.

    Prior to [1]_, vector images were incorrectly converted to coordinates.

    This was due to an incorrect call to `np.meshgrid`.

    [1]: https://forum.image.sc/t/missing-something-about-vectors-in-napari/117092
    """
    shape = (20, 10)
    data = np.zeros(shape + (2,))
    i, j = np.random.randint(shape)
    data[i, j] = np.random.random((2,))
    layer = Vectors(data)
    coord_data = layer.data
    non_zero_vectors = ~np.all(coord_data[:, 1] == 0, axis=-1)
    non_zero_coords = coord_data[non_zero_vectors, 0, :][0]
    np.testing.assert_equal(non_zero_coords, (i, j))


def test_no_args_vectors():
    """Test instantiating Vectors layer with no arguments"""
    layer = Vectors()
    assert layer.data.shape == (0, 2, 2)


def test_no_data_vectors_with_ndim():
    """Test instantiating Vectors layers with no data but specifying ndim"""
    layer = Vectors(ndim=2)
    assert layer.data.shape[-1] == 2


def test_incompatible_ndim_vectors():
    """Test instantiating Vectors layer with ndim argument incompatible with data"""
    data = np.empty((0, 2, 2))
    with pytest.raises(ValueError, match='must be equal to ndim'):
        Vectors(data, ndim=3)


def test_empty_vectors():
    """Test instantiating Vectors layer with empty coordinate-like 2D data."""
    shape = (0, 2, 2)
    data = np.empty(shape)
    layer = Vectors(data)
    np.testing.assert_array_equal(layer.data, data)
    assert layer.data.shape == shape
    assert layer.ndim == shape[2]
    assert layer._view_data.shape[2] == 2


@_legacy_color_api
def test_empty_vectors_with_features():
    """See the following for the points issues this covers:
    https://github.com/napari/napari/issues/5632
    https://github.com/napari/napari/issues/5634
    """
    vectors = Vectors(
        features={'a': np.empty(0, str)},
        feature_defaults={'a': 'x'},
        color='a',
        edge_color_cycle=list('rgb'),
    )

    vectors.data = np.concatenate((vectors.data, [[[0, 0], [1, 1]]]))
    vectors.feature_defaults['a'] = 'y'
    vectors.data = np.concatenate((vectors.data, [[[1, 1], [2, 2]]]))
    vectors.feature_defaults = {'a': 'z'}
    vectors.data = np.concatenate((vectors.data, [[[2, 2], [3, 3]]]))

    assert_colors_equal(vectors.color, list('rgb'))


def test_empty_vectors_with_property_choices():
    """Test instantiating Vectors layer with empty coordinate-like 2D data."""
    shape = (0, 2, 2)
    data = np.empty(shape)
    property_choices = {'angle': np.array([0.5], dtype=float)}
    layer = Vectors(data, property_choices=property_choices)
    np.testing.assert_array_equal(layer.data, data)
    assert layer.data.shape == shape
    assert layer.ndim == shape[2]
    assert layer._view_data.shape[2] == 2
    np.testing.assert_equal(layer.property_choices, property_choices)


def test_set_color_on_empty_layer():
    """Test that an edge color set on an empty layer is used for new vectors

    See: https://github.com/napari/napari/issues/5791
    """
    layer = Vectors()
    layer.color = 'blue'
    layer.data = np.array([[[0, 0], [1, 1]], [[1, 1], [2, 2]]])
    np.testing.assert_allclose(layer.color, [[0, 0, 1, 1]] * 2)


@_legacy_color_api
def test_empty_layer_with_edge_colormap():
    """Test creating an empty layer where the edge color is a colormap"""
    shape = (0, 2, 2)
    data = np.empty(shape)
    default_properties = {'angle': np.array([1.5], dtype=float)}
    layer = Vectors(
        data=data,
        property_choices=default_properties,
        color='angle',
        edge_colormap='gray',
    )

    assert layer.edge_color_mode == 'colormap'

    # color should remain empty when refreshing colors
    layer.refresh_colors(update_color_mapping=True)
    np.testing.assert_equal(layer.color, np.empty((0, 4)))


def test_empty_layer_with_edge_color_cycle():
    """Test creating an empty layer where the edge color is a color cycle"""
    shape = (0, 2, 2)
    data = np.empty(shape)
    default_properties = {'vector_type': np.array(['A'])}
    layer = Vectors(
        data=data,
        property_choices=default_properties,
        color='vector_type',
    )

    assert layer.edge_color_mode == 'cycle'

    # color should remain empty when refreshing colors
    layer.refresh_colors(update_color_mapping=True)
    np.testing.assert_equal(layer.color, np.empty((0, 4)))


def test_random_3D_vectors():
    """Test instantiating Vectors layer with random coordinate-like 3D data."""
    shape = (10, 2, 3)
    np.random.seed(0)
    data = np.random.random(shape)
    data[:, 0, :] = 20 * data[:, 0, :]
    layer = Vectors(data)
    np.testing.assert_array_equal(layer.data, data)
    assert layer.data.shape == shape
    assert layer.ndim == shape[2]
    assert layer._view_data.shape[2] == 2


def test_random_3D_vectors_image():
    """Test instantiating Vectors layer with random image-like 3D data."""
    shape = (12, 20, 10, 3)
    np.random.seed(0)
    data = np.random.random(shape)
    layer = Vectors(data)
    assert layer.data.shape == (12 * 20 * 10, 2, 3)
    assert layer.ndim == 3
    assert layer._view_data.shape[2] == 2


def test_no_data_3D_vectors_with_ndim():
    """Test instantiating Vectors layers with no data but specifying ndim"""
    layer = Vectors(ndim=3)
    assert layer.data.shape[-1] == 3


@pytest.mark.filterwarnings('ignore:Passing `np.nan`:DeprecationWarning:numpy')
def test_empty_3D_vectors():
    """Test instantiating Vectors layer with empty coordinate-like 3D data."""
    shape = (0, 2, 3)
    data = np.empty(shape)
    layer = Vectors(data)
    np.testing.assert_array_equal(layer.data, data)
    assert layer.data.shape == shape
    assert layer.ndim == shape[2]
    assert layer._view_data.shape[2] == 2


def test_data_setter():
    n_vectors_0 = 10
    shape = (n_vectors_0, 2, 3)
    np.random.seed(0)
    data = np.random.random(shape)
    data[:, 0, :] = 20 * data[:, 0, :]
    properties = {
        'prop_0': np.random.random((n_vectors_0,)),
        'prop_1': np.random.random((n_vectors_0,)),
    }
    layer = Vectors(data, properties=properties)

    assert len(layer.data) == n_vectors_0
    assert len(layer.color) == n_vectors_0
    assert len(layer.properties['prop_0']) == n_vectors_0
    assert len(layer.properties['prop_1']) == n_vectors_0

    # set the data with more vectors
    n_vectors_1 = 20
    data_1 = np.random.random((n_vectors_1, 2, 3))
    data_1[:, 0, :] = 20 * data_1[:, 0, :]
    layer.data = data_1

    assert len(layer.data) == n_vectors_1
    assert len(layer.color) == n_vectors_1
    assert len(layer.properties['prop_0']) == n_vectors_1
    assert len(layer.properties['prop_1']) == n_vectors_1

    # set the data with fewer vectors
    n_vectors_2 = 5
    data_2 = np.random.random((n_vectors_2, 2, 3))
    data_2[:, 0, :] = 20 * data_2[:, 0, :]
    layer.data = data_2

    assert len(layer.data) == n_vectors_2
    assert len(layer.color) == n_vectors_2
    assert len(layer.properties['prop_0']) == n_vectors_2
    assert len(layer.properties['prop_1']) == n_vectors_2


def test_properties_dataframe():
    """test if properties can be provided as a DataFrame"""
    np.random.seed(0)
    shape = (10, 2, 2)
    data = np.random.default_rng(0).random(shape)
    data[:, 0, :] = 20 * data[:, 0, :]
    properties = {'vector_type': np.array(['A', 'B'] * int(shape[0] / 2))}
    properties_df = pd.DataFrame(properties)
    properties_df = properties_df.astype(properties['vector_type'].dtype)
    layer = Vectors(data, properties=properties_df)
    np.testing.assert_equal(layer.properties, properties)

    # test adding a dataframe via the properties setter
    properties_2 = {'vector_type2': np.array(['A', 'B'] * int(shape[0] / 2))}
    properties_df2 = pd.DataFrame(properties_2)
    layer.properties = properties_df2
    np.testing.assert_equal(layer.properties, properties_2)


def test_adding_properties():
    """test adding properties to a Vectors layer"""
    rng = np.random.default_rng(0)
    shape = (10, 2, 2)
    data = rng.random(shape)
    data[:, 0, :] = 20 * data[:, 0, :]
    properties = {'vector_type': np.array(['A', 'B'] * int(shape[0] / 2))}
    layer = Vectors(data)

    # properties should start empty
    assert layer.properties == {}

    # add properties
    layer.properties = properties
    np.testing.assert_equal(layer.properties, properties)

    # removing a property that was the _edge_color_property should give a warning
    layer.color = 'vector_type'
    properties_2 = {
        'not_vector_type': np.array(['A', 'B'] * int(shape[0] / 2))
    }
    with pytest.warns(RuntimeWarning):
        layer.properties = properties_2

    # adding properties with the wrong length should raise an exception
    bad_properties = {'vector_type': np.array(['A', 'B'])}
    with pytest.raises(
        ValueError, match=r'does not match length|indices imply'
    ):
        layer.properties = bad_properties


def test_changing_data():
    """Test changing Vectors data."""
    shape_a = (10, 2, 2)
    np.random.seed(0)
    data_a = np.random.random(shape_a)
    data_a[:, 0, :] = 20 * data_a[:, 0, :]
    shape_b = (16, 2, 2)
    data_b = np.random.random(shape_b)
    data_b[:, 0, :] = 20 * data_b[:, 0, :]
    layer = Vectors(data_b)
    layer.data = data_b
    np.testing.assert_array_equal(layer.data, data_b)
    assert layer.data.shape == shape_b
    assert layer.ndim == shape_b[2]
    assert layer._view_data.shape[2] == 2


def test_name():
    """Test setting layer name."""
    np.random.seed(0)
    data = np.random.random((10, 2, 2))
    data[:, 0, :] = 20 * data[:, 0, :]
    layer = Vectors(data)
    assert layer.name == 'Vectors'

    layer = Vectors(data, name='random')
    assert layer.name == 'random'

    layer.name = 'vcts'
    assert layer.name == 'vcts'


def test_visiblity():
    """Test setting layer visibility."""
    np.random.seed(0)
    data = np.random.random((10, 2, 2))
    data[:, 0, :] = 20 * data[:, 0, :]
    layer = Vectors(data)
    assert layer.visible is True

    layer.visible = False
    assert layer.visible is False

    layer = Vectors(data, visible=False)
    assert layer.visible is False

    layer.visible = True
    assert layer.visible is True


def test_opacity():
    """Test setting layer opacity."""
    np.random.seed(0)
    data = np.random.random((10, 2, 2))
    data[:, 0, :] = 20 * data[:, 0, :]
    layer = Vectors(data)
    assert layer.opacity == 0.7

    layer.opacity = 0.5
    assert layer.opacity == 0.5

    layer = Vectors(data, opacity=0.6)
    assert layer.opacity == 0.6

    layer.opacity = 0.3
    assert layer.opacity == 0.3


def test_blending():
    """Test setting layer blending."""
    np.random.seed(0)
    data = np.random.random((10, 2, 2))
    data[:, 0, :] = 20 * data[:, 0, :]
    layer = Vectors(data)
    assert layer.blending == 'translucent'

    layer.blending = 'additive'
    assert layer.blending == 'additive'

    layer = Vectors(data, blending='additive')
    assert layer.blending == 'additive'

    layer.blending = 'opaque'
    assert layer.blending == 'opaque'


def test_width():
    """Test setting edge width."""
    np.random.seed(0)
    data = np.random.random((10, 2, 2))
    data[:, 0, :] = 20 * data[:, 0, :]
    layer = Vectors(data)
    assert layer.width == 1

    layer.width = 2
    assert layer.width == 2

    layer = Vectors(data, width=3)
    assert layer.width == 3


def test_invalid_color():
    """Test providing an invalid edge color raises an exception"""
    np.random.seed(0)
    shape = (10, 2, 2)
    data = np.random.random(shape)
    data[:, 0, :] = 20 * data[:, 0, :]
    layer = Vectors(data)

    with pytest.raises(TypeError, match='should be a ColorEncoding'):
        layer.color = 5


def test_color_direct():
    """Test setting edge color."""
    np.random.seed(0)
    data = np.random.random((10, 2, 2))
    data[:, 0, :] = 20 * data[:, 0, :]
    layer = Vectors(data)
    np.testing.assert_allclose(
        layer.color, np.repeat([[1, 0, 0, 1]], data.shape[0], axis=0)
    )

    # set edge color as an RGB array
    layer.color = [0, 0, 1]
    np.testing.assert_allclose(
        layer.color, np.repeat([[0, 0, 1, 1]], data.shape[0], axis=0)
    )

    # set edge color as an RGBA array
    layer.color = [0, 1, 0, 0.5]
    np.testing.assert_allclose(
        layer.color, np.repeat([[0, 1, 0, 0.5]], data.shape[0], axis=0)
    )

    # set all edge colors directly
    edge_colors = np.random.random((data.shape[0], 4))
    layer.color = edge_colors
    np.testing.assert_allclose(layer.color, edge_colors)


@_legacy_color_api
def test_edge_color_cycle():
    """Test creating Vectors where edge color is set by a color cycle"""
    np.random.seed(0)
    shape = (10, 2, 2)
    data = np.random.random(shape)
    data[:, 0, :] = 20 * data[:, 0, :]
    properties = {'vector_type': np.array(['A', 'B'] * int(shape[0] / 2))}
    color_cycle = ['red', 'blue']
    layer = Vectors(
        data,
        properties=properties,
        color='vector_type',
        edge_color_cycle=color_cycle,
    )
    np.testing.assert_equal(layer.properties, properties)
    edge_color_array = transform_color(color_cycle * int(shape[0] / 2))
    np.testing.assert_array_equal(layer.color, edge_color_array)


def test_edge_color_cycle_default():
    """Cycle mode without an explicit cycle still distinguishes the categories.

    The default used to be a single white, which made the mode a no-op: every category
    mapped to the same color, and picking "cycle" in the layer controls turned the whole
    layer white.
    """
    data = np.zeros((6, 2, 2))
    data[:, 1] = [1, 1]
    layer = Vectors(
        data,
        features={'vector_type': np.array(['A', 'B', 'C'] * 2)},
        color='vector_type',
    )

    assert layer.edge_color_mode == 'cycle'
    assert len(np.unique(layer.color, axis=0)) > 1


def test_switching_edge_color_mode_fires_color_event():
    """Switching modes moves the layer in and out of a feature mapping.

    The direct setter used to assign an attribute nothing reads (`_edge_color_mode`), so
    the layer stayed in colormap/cycle mode and only the event fired — Points and Shapes
    switch as expected. Switching back to colormap remaps every color, so it also has to
    emit `color` or the renderers keep drawing the stale ones.
    """
    data = np.zeros((6, 2, 2))
    data[:, 1] = [1, 1]
    layer = Vectors(
        data,
        features={'phase': np.linspace(-1, 1, 6)},
        color='phase',
    )
    assert layer.edge_color_mode == 'colormap'

    layer.edge_color_mode = 'direct'

    assert layer.edge_color_mode == 'direct'

    layer.color = 'yellow'
    events = []
    layer.events.color.connect(events.append)

    layer.edge_color_mode = 'colormap'

    assert len(events) == 1
    assert len(np.unique(layer.color, axis=0)) == 6


@_legacy_color_api
def test_setting_a_feature_as_color_emits_the_mode_change():
    data = np.zeros((6, 2, 2))
    data[:, 1] = [1, 1]
    layer = Vectors(data, features={'phase': np.linspace(-1, 1, 6)})
    heard = []
    layer.events.edge_color_mode.connect(lambda event: heard.append(event))

    layer.color = 'phase'

    assert layer.edge_color_mode == 'colormap'
    assert len(heard) == 1


@_legacy_color_api
def test_setting_the_current_edge_color_mode_does_not_emit():
    data = np.zeros((6, 2, 2))
    data[:, 1] = [1, 1]
    layer = Vectors(data)
    heard = []
    layer.events.edge_color_mode.connect(lambda event: heard.append(event))

    layer.edge_color_mode = 'direct'

    assert heard == []


@_legacy_color_api
def test_edge_color_colormap():
    """Test creating Vectors where edge color is set by a colormap"""
    shape = (10, 2)
    shape = (10, 2, 2)
    data = np.random.random(shape)
    data[:, 0, :] = 20 * data[:, 0, :]
    properties = {'angle': np.array([0, 1.5] * int(shape[0] / 2))}
    layer = Vectors(
        data,
        properties=properties,
        color='angle',
        edge_colormap='gray',
    )
    np.testing.assert_equal(layer.properties, properties)
    assert layer.edge_color_mode == 'colormap'
    edge_color_array = transform_color(['black', 'white'] * int(shape[0] / 2))
    np.testing.assert_array_equal(layer.color, edge_color_array)

    # change the color cycle - color should not change
    layer.edge_color_cycle = ['red', 'blue']
    np.testing.assert_array_equal(layer.color, edge_color_array)

    # adjust the clims
    layer.edge_contrast_limits = (0, 3)
    layer.refresh_colors(update_color_mapping=False)
    np.testing.assert_allclose(layer.color[-1], [0.5, 0.5, 0.5, 1])

    # change the colormap
    new_colormap = 'viridis'
    layer.edge_colormap = new_colormap
    assert layer.edge_colormap.name == new_colormap

    # test adding a colormap with a vispy Colormap object
    layer.edge_colormap = get_colormap('gray')
    assert 'unnamed colormap' in layer.edge_colormap.name


@_legacy_color_api
def test_edge_color_map_non_numeric_property():
    """Test setting color as a color map of a
    non-numeric property raises an error
    """
    np.random.seed(0)
    shape = (10, 2, 2)
    data = np.random.random(shape)
    data[:, 0, :] = 20 * data[:, 0, :]
    properties = {'vector_type': np.array(['A', 'B'] * int(shape[0] / 2))}
    color_cycle = ['red', 'blue']
    initial_color = [0, 1, 0, 1]
    layer = Vectors(
        data,
        properties=properties,
        color=initial_color,
        edge_color_cycle=color_cycle,
        edge_colormap='gray',
    )
    # layer should start out in direct edge color mode with all green vectors
    assert layer.edge_color_mode == 'direct'
    np.testing.assert_allclose(
        layer.color, np.repeat([initial_color], shape[0], axis=0)
    )

    # switching to colormap mode should raise an error because the 'vector_type' is non-numeric
    layer.color = 'vector_type'
    with pytest.raises(TypeError):
        layer.edge_color_mode = 'colormap'


@_legacy_color_api
def test_switching_edge_color_mode():
    """Test transitioning between all color modes"""
    np.random.seed(0)
    shape = (10, 2, 2)
    data = np.random.random(shape)
    data[:, 0, :] = 20 * data[:, 0, :]
    properties = {
        'magnitude': np.arange(shape[0]),
        'vector_type': np.array(['A', 'B'] * int(shape[0] / 2)),
    }
    color_cycle = ['red', 'blue']
    initial_color = [0, 1, 0, 1]
    layer = Vectors(
        data,
        properties=properties,
        color=initial_color,
        edge_color_cycle=color_cycle,
        edge_colormap='gray',
    )
    # layer should start out in direct edge color mode with all green vectors
    assert layer.edge_color_mode == 'direct'
    np.testing.assert_allclose(
        layer.color, np.repeat([initial_color], shape[0], axis=0)
    )

    # the edge color is not derived from a feature
    assert not hasattr(layer.style.color, 'feature')

    # transitioning to colormap automatically selects the first feature
    with pytest.warns(FutureWarning, match='edge_color_mode is deprecated'):
        layer.edge_color_mode = 'colormap'
    assert layer.style.color.feature == next(iter(properties))
    np.testing.assert_allclose(layer.color[-1], [1, 1, 1, 1])

    # switch to color cycle
    layer.edge_color_mode = 'cycle'
    layer.color = 'vector_type'
    edge_color_array = transform_color(color_cycle * int(shape[0] / 2))
    np.testing.assert_allclose(layer.color, edge_color_array)

    # switch back to direct, edge_colors shouldn't change
    edge_colors = layer.color
    layer.edge_color_mode = 'direct'
    np.testing.assert_allclose(layer.color, edge_colors)


def test_properties_color_mode_without_properties():
    """Test that switching to a colormode requiring
    properties without properties defined raises an exceptions
    """
    rng = np.random.default_rng(0)
    shape = (10, 2, 2)
    data = rng.random(shape)
    data[:, 0, :] = 20 * data[:, 0, :]
    layer = Vectors(data)
    assert layer.properties == {}

    with pytest.raises(ValueError, match=r'requires at least one feature'):
        layer.edge_color_mode = 'colormap'

    with pytest.raises(ValueError, match=r'requires at least one feature'):
        layer.edge_color_mode = 'cycle'


def test_length():
    """Test setting length."""
    rng = np.random.default_rng(0)
    data = rng.random((10, 2, 2))
    data[:, 0, :] = 20 * data[:, 0, :]
    layer = Vectors(data)
    assert layer.length == 1

    layer.length = 2
    assert layer.length == 2

    layer = Vectors(data, length=3)
    assert layer.length == 3


def test_thumbnail():
    """Test the image thumbnail for square data."""
    np.random.seed(0)
    data = np.random.random((10, 2, 2))
    data[:, 0, :] = 18 * data[:, 0, :] + 1
    data[0, :, :] = [0, 0]
    data[-1, 0, :] = [20, 20]
    data[-1, 1, :] = [0, 0]
    layer = Vectors(data)
    layer._update_thumbnail()
    assert layer.thumbnail.shape == layer._thumbnail_shape


def test_big_thumbail():
    """Test the image thumbnail with n_vectors > _max_vectors_thumbnail"""
    np.random.seed(0)
    n_vectors = int(1.5 * Vectors._max_vectors_thumbnail)
    data = np.random.random((n_vectors, 2, 2))
    data[:, 0, :] = 18 * data[:, 0, :] + 1
    data[0, :, :] = [0, 0]
    data[-1, 0, :] = [20, 20]
    data[-1, 1, :] = [0, 0]
    layer = Vectors(data)
    layer._update_thumbnail()
    assert layer.thumbnail.shape == layer._thumbnail_shape


def test_value():
    """Test getting the value of the data at the current coordinates."""
    np.random.seed(0)
    data = np.random.random((10, 2, 2))
    data[:, 0, :] = 20 * data[:, 0, :]
    layer = Vectors(data)
    value = layer.get_value((0,) * 2)
    assert value is None


@pytest.mark.parametrize(
    ('position', 'view_direction', 'dims_displayed', 'world'),
    [
        ((0, 0, 0), [1, 0, 0], [0, 1, 2], False),
        ((0, 0, 0), [1, 0, 0], [0, 1, 2], True),
        ((0, 0, 0, 0), [0, 1, 0, 0], [1, 2, 3], True),
    ],
)
def test_value_3d(position, view_direction, dims_displayed, world):
    """Currently get_value should return None in 3D"""
    np.random.seed(0)
    data = np.random.random((10, 2, 3))
    data[:, 0, :] = 20 * data[:, 0, :]
    layer = Vectors(data)
    layer._slice_dims(Dims(ndim=3, ndisplay=3))
    value = layer.get_value(
        position,
        view_direction=view_direction,
        dims_displayed=dims_displayed,
        world=world,
    )
    assert value is None


def test_message():
    """Test converting value and coords to message."""
    np.random.seed(0)
    data = np.random.random((10, 2, 2))
    data[:, 0, :] = 20 * data[:, 0, :]
    layer = Vectors(data)
    msg = layer.get_status((0,) * 2)
    assert isinstance(msg, dict)


def test_world_data_extent():
    """Test extent after applying transforms."""
    # data input format is start position, then length.
    data = [[(7, -5, -3), (1, -1, 2)], [(0, 0, 0), (4, 30, 12)]]
    min_val = (0, -6, -3)
    max_val = (8, 30, 12)
    layer = Vectors(np.array(data))
    extent = np.array((min_val, max_val))
    check_layer_world_data_extent(layer, extent, (3, 1, 1), (10, 20, 5))


def test_thick_slicing():
    coords = np.array([[[0, 0, 0], [3, 3, 3]], [[10, 0, 0], [-3, -3, -3]]])
    layer = Vectors(coords)

    layer._slice_dims(Dims(ndim=3, point=(0, 0, 0)))
    assert np.array_equal(layer._view_indices, [0])

    layer._slice_dims(Dims(ndim=3, point=(1, 0, 0)))
    assert np.array_equal(layer._view_indices, [])

    layer.projection_mode = VectorsProjectionMode.FADE

    layer._slice_dims(
        Dims(
            ndim=3,
            point=(1, 0, 0),
            margin_left=(2, 0, 0),
        )
    )

    assert np.array_equal(layer._view_indices, [0])
    assert np.array_equal(layer._view_alphas, [0.5])

    # test without thickness
    layer._slice_dims(Dims(ndim=3, point=(1, 0, 0)))
    assert np.array_equal(layer._view_indices, [])


def test_empty_data_from_tuple():
    """Test that empty data raises an error."""
    layer = Vectors(name='vector', ndim=3)
    layer2 = Vectors.create(*layer.as_layer_data_tuple())
    assert layer2.data.size == 0


def test_docstring():
    validate_all_params_in_docstring(Vectors)
    validate_kwargs_sorted(Vectors)


def test_colorbar_overlay():
    layer = Vectors()
    assert layer.colorbar is layer._overlays['colorbar']


def test_edge_color_is_a_deprecated_alias_of_color():
    data = np.random.random((3, 2, 2))
    with pytest.warns(FutureWarning, match='edge_color'):
        layer = Vectors(data, edge_color='blue')
    assert_colors_equal(layer.color, ['blue'] * 3)
    with pytest.warns(FutureWarning, match='edge_color'):
        layer.edge_color = 'green'
    assert_colors_equal(layer.color, ['green'] * 3)


def test_edge_width_is_a_deprecated_alias_of_width():
    data = np.random.random((3, 2, 2))
    with pytest.warns(FutureWarning, match='edge_width'):
        layer = Vectors(data, edge_width=3)
    assert layer.width == 3
    with pytest.warns(FutureWarning, match='edge_width'):
        layer.edge_width = 2
    assert layer.width == 2
    with pytest.warns(FutureWarning, match='edge_width'):
        assert layer.edge_width == 2
    heard = []
    with pytest.warns(FutureWarning, match='edge_width'):
        layer.events.edge_width.connect(heard.append)
    layer.width = 4
    assert heard
