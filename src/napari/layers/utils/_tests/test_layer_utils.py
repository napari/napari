import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from dask import array as da

from napari.layers.utils.layer_utils import (
    _FeatureTable,
    _resize_to_thumbnail,
    _unique_element,
    calc_data_range,
    coerce_current_properties,
    compute_multiscale_level,
    convert_to_uint8,
    dataframe_to_properties,
    dims_displayed_world_to_layer,
    expand_corners_to_chunk_boundaries,
    get_current_properties,
    register_layer_attr_action,
    segment_normal,
)
from napari.utils.key_bindings import KeymapHandler, KeymapProvider

data_dask = da.random.random(
    size=(100_000, 1000, 1000), chunks=(1, 1000, 1000)
)
data_dask_8b = da.random.randint(
    0, 100, size=(1_000, 10, 10), chunks=(1, 10, 10), dtype=np.uint8
)
data_dask_1d = da.random.random(size=(20_000_000,), chunks=(5000,))

data_dask_1d_rgb = da.random.random(size=(5_000_000, 3), chunks=(50_000, 3))

data_dask_plane = da.random.random(
    size=(100_000, 100_000), chunks=(1000, 1000)
)


@pytest.mark.parametrize(
    ('image_shape', 'thumbnail_shape', 'expected_shape'),
    [
        # Downsampling preserves the aspect ratio.
        ((64, 64), (32, 32), (32, 32)),
        ((64, 3), (32, 32), (32, 2)),
        ((64, 5), (32, 32), (32, 2)),
        ((17, 43), (32, 32), (13, 32)),
        ((249, 548), (32, 32), (15, 32)),
        # Fractional sizes are rounded to the nearest integer (halves to even).
        ((63, 65), (32, 32), (31, 32)),
        # Single-pixel dimensions are preserved rather than dropped.
        ((1, 2048), (32, 32), (1, 32)),
        ((2048, 1), (32, 32), (32, 1)),
        # Small images are upscaled to fit the thumbnail.
        ((1, 1), (32, 32), (32, 32)),
        ((3, 4), (32, 32), (24, 32)),
        ((7, 11), (1, 2), (1, 2)),
        # Extra (e.g. channel) dimensions are left untouched.
        ((45, 60, 3), (32, 32), (24, 32, 3)),
        ((39, 21, 4), (32, 32), (32, 17, 4)),
    ],
)
def test_resize_to_thumbnail_shape(
    image_shape, thumbnail_shape, expected_shape
):
    image = np.arange(np.prod(image_shape), dtype=np.uint64).reshape(
        image_shape
    )
    result = _resize_to_thumbnail(image, thumbnail_shape)
    assert result.shape == expected_shape


@pytest.mark.parametrize(
    ('image', 'thumbnail_shape', 'expected'),
    [
        (np.arange(16).reshape(4, 4), (2, 2), [[0, 3], [12, 15]]),
        (
            np.arange(35).reshape(5, 7),
            (3, 4),
            [[0, 2, 4, 6], [14, 16, 18, 20], [28, 30, 32, 34]],
        ),
    ],
)
def test_resize_to_thumbnail_samples_corners(image, thumbnail_shape, expected):
    """Output samples include the input's first and last rows and columns."""
    np.testing.assert_array_equal(
        _resize_to_thumbnail(image, thumbnail_shape), expected
    )


def test_resize_to_thumbnail_channels_sampled_independently() -> None:
    """Sampling of the first two dimensions is independent of channels."""
    image = np.arange(17 * 43 * 2).reshape(17, 43, 2)
    result = _resize_to_thumbnail(image, (32, 32))
    for channel in range(image.shape[-1]):
        np.testing.assert_array_equal(
            result[..., channel],
            _resize_to_thumbnail(image[..., channel], (32, 32)),
        )


@pytest.mark.parametrize(
    'dtype',
    [
        np.uint8,
        np.uint16,
        np.float16,
        np.float32,
        np.dtype(np.uint64).newbyteorder('S'),
        np.dtype(np.float32).newbyteorder('S'),
    ],
)
def test_resize_to_thumbnail_preserves_dtype(dtype) -> None:
    """The input dtype is kept, with non-native byte orders normalized."""
    dtype = np.dtype(dtype)
    image = np.arange(17 * 43).reshape(17, 43).astype(dtype)
    result = _resize_to_thumbnail(image, (32, 32))
    assert result.dtype == dtype.newbyteorder('=')
    assert result.dtype.isnative


def _make_chunked(shape, chunks):
    """Build a minimal array-like exposing ``shape`` and ``chunks``."""
    return SimpleNamespace(shape=shape, chunks=chunks)


@pytest.mark.parametrize(
    ('data', 'expected'),
    [
        # dask-style: explicit per-axis chunk sizes.
        (_make_chunked((10, 10), ((4, 4, 2), (3, 3, 3, 1))), [[0, 3], [7, 8]]),
        # zarr-style: a single regular chunk size per axis.
        (_make_chunked((10, 10), (4, 3)), [[0, 3], [7, 8]]),
        # numpy: no chunk metadata, corners returned unchanged.
        (np.zeros((10, 10)), [[2, 4], [5, 7]]),
    ],
    ids=['dask', 'zarr', 'numpy'],
)
def test_expand_corners_to_chunk_boundaries(data, expected):
    corners = np.array([[2, 4], [5, 7]])

    np.testing.assert_array_equal(
        expand_corners_to_chunk_boundaries(corners, data, range(2)),
        expected,
    )
    np.testing.assert_array_equal(corners, [[2, 4], [5, 7]])


@pytest.mark.parametrize(
    'data',
    [
        _make_chunked((6, 10, 10), ((2, 2, 2), (4, 4, 2), (3, 3, 3, 1))),
        _make_chunked((6, 10, 10), (2, 4, 3)),
    ],
    ids=['dask', 'zarr'],
)
def test_expand_corners_to_chunk_boundaries_leaves_sliced_axis(data):
    # A 3D array displayed in 2D: axis 0 is sliced and must not be expanded,
    # only the displayed axes (1, 2) snap out to chunk boundaries.
    corners = np.array([[3, 2, 4], [3, 5, 7]])

    np.testing.assert_array_equal(
        expand_corners_to_chunk_boundaries(corners, data, [1, 2]),
        [[3, 0, 3], [3, 7, 8]],
    )


def test_expand_corners_to_chunk_boundaries_tensorstore():
    # tensorstore exposes chunking via chunk_layout.read_chunk, not `chunks`,
    # but the per-axis read-chunk shape matches the zarr form and expands the
    # same way.
    ts = pytest.importorskip('tensorstore')
    data = ts.open(
        {
            'driver': 'zarr3',
            'kvstore': {'driver': 'memory'},
            'metadata': {
                'shape': [10, 10],
                'chunk_grid': {
                    'name': 'regular',
                    'configuration': {'chunk_shape': [4, 3]},
                },
                'data_type': 'uint8',
            },
            'create': True,
        }
    ).result()
    corners = np.array([[2, 4], [5, 7]])

    np.testing.assert_array_equal(
        expand_corners_to_chunk_boundaries(corners, data, range(2)),
        [[0, 3], [7, 8]],
    )


def test_calc_data_range():
    # all zeros should return [0, 1] by default
    data = np.zeros((10, 10))
    clim = calc_data_range(data)
    np.testing.assert_array_equal(clim, (0, 1))

    # all ones should return [0, 1] by default
    data = np.ones((10, 10))
    clim = calc_data_range(data)
    np.testing.assert_array_equal(clim, (0, 1))

    # return min and max
    data = np.random.random((10, 15))
    data[0, 0] = 0
    data[0, 1] = 2
    clim = calc_data_range(data)
    np.testing.assert_array_equal(clim, (0, 2))

    # return min and max
    data = np.random.random((6, 10, 15))
    data[0, 0, 0] = 0
    data[0, 0, 1] = 2
    clim = calc_data_range(data)
    np.testing.assert_array_equal(clim, (0, 2))

    # Try large data
    data = np.zeros((1000, 2000))
    data[0, 0] = 0
    data[0, 1] = 2
    clim = calc_data_range(data)
    np.testing.assert_array_equal(clim, (0, 2))

    # Try large data multidimensional
    data = np.zeros((3, 1000, 1000))
    data[0, 0, 0] = 0
    data[0, 0, 1] = 2
    clim = calc_data_range(data)
    np.testing.assert_array_equal(clim, (0, 2))

    data = np.zeros((10_000, 10_000))
    data[0, 0] = -1
    data[-1, -1] = 10
    clim = calc_data_range(data)
    np.testing.assert_array_equal(clim, (-1, 10))

    # check that dtype guessing/kwarg works properly (see #8149)
    data = np.zeros((10, 10, 10), dtype=np.uint8)
    clim = calc_data_range(data)
    np.testing.assert_array_equal(clim, (0, 255))

    data = np.zeros((10, 10, 10), dtype=np.float32)
    clim = calc_data_range(data, dtype=np.uint8)
    np.testing.assert_array_equal(clim, (0, 255))


def test_calc_data_range_percentiles_ignore_outliers():
    data = np.arange(101, dtype=float)  # 0, 1, ..., 100
    data[-1] = 60_000  # one outlier
    assert calc_data_range(data) == (0, 60_000)
    assert calc_data_range(data, percentiles=(1, 99)) == (1, 99)


@pytest.mark.parametrize('shape', [(20, 30), (5, 20, 30)])
def test_calc_data_range_percentiles_0_100_is_min_max(shape):
    data = np.arange(np.prod(shape), dtype=float).reshape(shape)
    assert calc_data_range(data, percentiles=(0, 100)) == calc_data_range(data)


def test_calc_data_range_percentiles_ignore_non_finite():
    data = np.array([np.nan, np.inf, -np.inf, *range(101)], dtype=float)
    assert calc_data_range(data, percentiles=(1, 99)) == (1, 99)
    # no finite values at all: same fallback as without percentiles
    all_nan = np.full(10, np.nan)
    assert calc_data_range(all_nan, percentiles=(1, 99)) == (0, 1)


def test_calc_data_range_percentiles_uint8():
    """uint8 data always uses the full (0, 255) range, as without percentiles."""
    data = np.full((10, 10), 20, dtype=np.uint8)
    np.testing.assert_array_equal(
        calc_data_range(data, percentiles=(1, 99)), (0, 255)
    )


@pytest.mark.parametrize('dtype', [float, np.uint8])
@pytest.mark.parametrize(
    'percentiles', [(99, 1), (50, 50), (-1, 99), (1, 101)]
)
def test_calc_data_range_invalid_percentiles(percentiles, dtype):
    with pytest.raises(ValueError, match='percentiles'):
        calc_data_range(
            np.zeros((10, 10), dtype=dtype), percentiles=percentiles
        )


def test_calc_data_range_percentiles_bool():
    data = np.eye(4, dtype=bool)
    assert calc_data_range(data, percentiles=(1, 99)) == (0, 1)


@pytest.mark.parametrize(
    ('data', 'expected'),
    [
        # one -30_000 among 30_000s: the low percentile is interpolated
        (
            np.array([-30_000] + [30_000] * 99, dtype=np.int16),
            (29_400, 30_000),
        ),
        (np.array([-60_000, 60_000], dtype=np.float16), (-58_800, 58_800)),
    ],
    ids=['int16', 'float16'],
)
def test_calc_data_range_percentiles_no_overflow(data, expected):
    """The percentile interpolation must not overflow in small dtypes."""
    np.testing.assert_allclose(
        calc_data_range(data, percentiles=(1, 99)), expected
    )


def test_calc_data_range_percentiles_pooled_samples():
    """For large data, percentiles are computed on all the samples together."""
    data = da.arange(20_000_000, dtype=float, chunks=1_000_000)
    center = 10_000_000
    # the samples used for large 1D data: start, middle and end
    samples = np.concatenate(
        [
            np.arange(0, 4096),
            np.arange(center - 2048, center + 2048),
            np.arange(20_000_000 - 4096, 20_000_000),
        ]
    )
    expected = np.percentile(samples, (1, 99))
    np.testing.assert_allclose(
        calc_data_range(data, percentiles=(1, 99)), expected
    )


@pytest.mark.parametrize('percentiles', [None, (1, 99)])
@pytest.mark.parametrize(
    'data',
    [data_dask_8b, data_dask, data_dask_1d, data_dask_1d_rgb, data_dask_plane],
)
def test_calc_data_range_fast(data, percentiles):
    now = time.monotonic()
    val = calc_data_range(data, percentiles=percentiles)
    assert len(val) > 0
    elapsed = time.monotonic() - now
    assert elapsed < 5, 'test took too long, computation was likely not lazy'


def test_compute_multiscale_level_ignores_non_downsampled_dimension():
    level = compute_multiscale_level(
        requested_shape=np.array((2000, 20_000)),
        shape_threshold=np.array((1024, 1024)),
        downsample_factors=np.array(
            [
                (1, 1),
                (1, 2),
                (1, 4),
                (1, 8),
                (1, 16),
                (1, 32),
            ]
        ),
    )
    assert level == 4


def test_compute_multiscale_level_ignores_dimension_below_threshold():
    level = compute_multiscale_level(
        requested_shape=np.array((700, 20_000)),
        shape_threshold=np.array((1024, 1024)),
        downsample_factors=np.array(
            [
                (1, 1),
                (2, 2),
                (4, 4),
                (8, 8),
                (16, 16),
                (32, 32),
            ]
        ),
    )
    assert level == 4


def test_compute_multiscale_level_returns_zero_when_view_fits_canvas():
    level = compute_multiscale_level(
        requested_shape=np.array((700, 800)),
        shape_threshold=np.array((1024, 1024)),
        downsample_factors=np.array(
            [
                (1, 1),
                (2, 2),
                (4, 4),
            ]
        ),
    )
    assert level == 0


def test_segment_normal_2d():
    a = np.array([1, 1])
    b = np.array([1, 10])

    unit_norm = segment_normal(a, b)
    np.testing.assert_array_equal(unit_norm, np.array([1, 0]))


def test_segment_normal_3d():
    a = np.array([1, 1, 0])
    b = np.array([1, 10, 0])
    p = np.array([1, 0, 0])

    unit_norm = segment_normal(a, b, p)
    np.testing.assert_array_equal(unit_norm, np.array([0, 0, -1]))


@pytest.mark.parametrize(
    ('array', 'expected'),
    [
        (np.array([]), None),
        (np.array([1]), 1),
        (np.array([1, 1, 1]), 1),
        (np.array([1, 2, 1]), None),
    ],
)
def test_unique_element_scalar(array, expected):
    result = _unique_element(array)
    if expected is None:
        assert result is None
    else:
        assert result == expected


@pytest.mark.parametrize(
    ('array', 'expected'),
    [
        ([], None),
        ([1], 1),
        ([1, 1, 1], 1),
        ([1, 2, 1], None),
        (['a'], 'a'),
        (['a', 'a'], 'a'),
        (['a', 'b'], None),
    ],
)
def test_unique_element_plain_sequence(array, expected):
    # non-array sequences (e.g. values gathered from multiple layers)
    assert _unique_element(array) == expected


def test_unique_element_single_list_valued_element():
    # https://github.com/napari/napari/issues/9379
    # A single selected point has no ambiguity: its list-valued feature
    # is trivially "unique" and should be returned, not treated as
    # unknown.
    array = np.empty(1, dtype=object)
    array[0] = [1, 2, 3]
    assert _unique_element(array) == [1, 2, 3]


def test_unique_element_multiple_identical_list_valued_elements():
    array = np.empty(3, dtype=object)
    array[:] = [[1, 2], [1, 2], [1, 2]]
    assert _unique_element(array) == [1, 2]


def test_unique_element_multiple_differing_list_valued_elements():
    array = np.empty(3, dtype=object)
    array[:] = [[1, 2], [3, 4], [1, 2]]
    assert _unique_element(array) is None


def test_unique_element_single_ndarray_valued_element():
    # e.g. a single selected point's RGBA color, stored as an object
    # array of 1D arrays.
    array = np.empty(1, dtype=object)
    array[0] = np.array([1.0, 0.0, 0.0, 1.0])
    np.testing.assert_array_equal(_unique_element(array), [1.0, 0.0, 0.0, 1.0])


def test_unique_element_multiple_identical_ndarray_valued_elements():
    array = np.empty(2, dtype=object)
    array[0] = np.array([1.0, 0.0, 0.0, 1.0])
    array[1] = np.array([1.0, 0.0, 0.0, 1.0])
    np.testing.assert_array_equal(_unique_element(array), [1.0, 0.0, 0.0, 1.0])


def test_unique_element_multiple_ragged_ndarray_valued_elements():
    # Differently-shaped elements must not raise a broadcasting error;
    # they are simply not unique.
    array = np.empty(2, dtype=object)
    array[0] = np.array([1.0, 0.0])
    array[1] = np.array([1.0, 0.0, 0.0])
    assert _unique_element(array) is None


def test_unique_element_2d_array_rows():
    # The common real case: border_color/face_color stored directly as
    # an (N, 4) float array, not an object array of sub-arrays.
    identical = np.array([[1.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]])
    np.testing.assert_array_equal(
        _unique_element(identical), [1.0, 0.0, 0.0, 1.0]
    )

    differing = np.array([[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]])
    assert _unique_element(differing) is None


def test_dataframe_to_properties():
    properties = {'point_type': np.array(['A', 'B'] * 5)}
    properties_df = pd.DataFrame(properties)
    converted_properties = dataframe_to_properties(properties_df)
    np.testing.assert_equal(converted_properties, properties)


def test_get_current_properties_with_properties_then_last_values():
    properties = {
        'face_color': np.array(['cyan', 'red', 'red']),
        'angle': np.array([0.5, 1.5, 1.5]),
    }

    current_properties = get_current_properties(properties, {}, 3)

    assert current_properties == {
        'face_color': 'red',
        'angle': 1.5,
    }


def test_get_current_properties_with_property_choices_then_first_values():
    properties = {
        'face_color': np.empty(0, dtype=str),
        'angle': np.empty(0, dtype=float),
    }
    property_choices = {
        'face_color': np.array(['cyan', 'red']),
        'angle': np.array([0.5, 1.5]),
    }

    current_properties = get_current_properties(
        properties,
        property_choices,
    )

    assert current_properties == {
        'face_color': 'cyan',
        'angle': 0.5,
    }


def test_coerce_current_properties_valid_values():
    current_properties = {
        'annotation': ['leg'],
        'confidence': 1,
        'annotator': 'ash',
        'model': np.array(['best']),
    }
    expected_current_properties = {
        'annotation': np.array(['leg']),
        'confidence': np.array([1]),
        'annotator': np.array(['ash']),
        'model': np.array(['best']),
    }
    coerced_current_properties = coerce_current_properties(current_properties)

    for k in coerced_current_properties:
        value = coerced_current_properties[k]
        assert isinstance(value, np.ndarray)
        np.testing.assert_equal(value, expected_current_properties[k])


def test_coerce_current_properties_invalid_values():
    current_properties = {
        'annotation': ['leg'],
        'confidence': 1,
        'annotator': 'ash',
        'model': np.array(['best', 'best_v2_final']),
    }

    with pytest.raises(ValueError, match='should have length 1'):
        _ = coerce_current_properties(current_properties)


@pytest.mark.parametrize(
    ('dims_displayed', 'ndim_world', 'ndim_layer', 'expected'),
    [
        ([1, 2, 3], 4, 4, [1, 2, 3]),
        ([0, 1, 2], 4, 4, [0, 1, 2]),
        ([1, 2, 3], 4, 3, [0, 1, 2]),
        ([0, 1, 2], 4, 3, [2, 0, 1]),
        ([1, 2, 3], 4, 2, [0, 1]),
        ([0, 1, 2], 3, 3, [0, 1, 2]),
        ([0, 1], 2, 2, [0, 1]),
        ([1, 0], 2, 2, [1, 0]),
    ],
)
def test_dims_displayed_world_to_layer(
    dims_displayed, ndim_world, ndim_layer, expected
):
    dims_displayed_layer = dims_displayed_world_to_layer(
        dims_displayed, ndim_world=ndim_world, ndim_layer=ndim_layer
    )
    np.testing.assert_array_equal(dims_displayed_layer, expected)


def test_feature_table_from_layer_with_none_then_empty():
    feature_table = _FeatureTable.from_layer(features=None)
    assert feature_table.values.shape == (0, 0)


def test_feature_table_from_layer_with_num_data_only():
    feature_table = _FeatureTable.from_layer(num_data=5)
    assert feature_table.values.shape == (5, 0)
    assert feature_table.defaults.shape == (1, 0)


def test_feature_table_from_layer_with_empty_int_features():
    feature_table = _FeatureTable.from_layer(
        features={'a': np.empty(0, dtype=np.int64)}
    )
    assert feature_table.values['a'].dtype == np.int64
    assert len(feature_table.values['a']) == 0
    assert feature_table.defaults['a'].dtype == np.int64
    assert feature_table.defaults['a'][0] == 0


def test_feature_table_from_layer_with_properties_and_num_data():
    properties = {
        'class': np.array(['sky', 'person', 'building', 'person']),
        'confidence': np.array([0.2, 0.5, 1, 0.8]),
        'varying_length_prop': np.array(
            [[0], [0, 0, 0], [0, 0], [0]], dtype=object
        ),
    }

    feature_table = _FeatureTable.from_layer(properties=properties, num_data=4)

    features = feature_table.values
    assert features.shape == (4, 3)
    np.testing.assert_array_equal(features['class'], properties['class'])
    np.testing.assert_array_equal(
        features['confidence'], properties['confidence']
    )
    np.testing.assert_array_equal(
        features['varying_length_prop'], properties['varying_length_prop']
    )

    defaults = feature_table.defaults
    assert defaults.shape == (1, 3)
    assert defaults['class'][0] == properties['class'][-1]
    assert defaults['confidence'][0] == properties['confidence'][-1]
    assert (
        defaults['varying_length_prop'][0]
        == properties['varying_length_prop'][-1]
    )


def test_feature_table_from_layer_with_properties_and_choices():
    properties = {
        'class': np.array(['sky', 'person', 'building', 'person']),
    }
    property_choices = {
        'class': np.array(['building', 'person', 'sky']),
    }

    feature_table = _FeatureTable.from_layer(
        properties=properties, property_choices=property_choices, num_data=4
    )

    features = feature_table.values
    assert features.shape == (4, 1)
    class_column = features['class']
    np.testing.assert_array_equal(class_column, properties['class'])
    assert isinstance(class_column.dtype, pd.CategoricalDtype)
    np.testing.assert_array_equal(
        class_column.dtype.categories, property_choices['class']
    )
    defaults = feature_table.defaults
    assert defaults.shape == (1, 1)
    assert defaults['class'][0] == properties['class'][-1]


def test_feature_table_from_layer_with_choices_only():
    property_choices = {
        'class': np.array(['building', 'person', 'sky']),
    }

    feature_table = _FeatureTable.from_layer(
        property_choices=property_choices, num_data=0
    )

    features = feature_table.values
    assert features.shape == (0, 1)
    class_column = features['class']
    assert isinstance(class_column.dtype, pd.CategoricalDtype)
    np.testing.assert_array_equal(
        class_column.dtype.categories, property_choices['class']
    )
    defaults = feature_table.defaults
    assert defaults.shape == (1, 1)
    assert defaults['class'][0] == property_choices['class'][0]


def test_feature_table_from_layer_with_empty_properties_and_choices():
    properties = {
        'class': np.array([]),
    }
    property_choices = {
        'class': np.array(['building', 'person', 'sky']),
    }

    feature_table = _FeatureTable.from_layer(
        properties=properties, property_choices=property_choices, num_data=0
    )

    features = feature_table.values
    assert features.shape == (0, 1)
    class_column = features['class']
    assert isinstance(class_column.dtype, pd.CategoricalDtype)
    np.testing.assert_array_equal(
        class_column.dtype.categories, property_choices['class']
    )
    defaults = feature_table.defaults
    assert defaults.shape == (1, 1)
    assert defaults['class'][0] == property_choices['class'][0]


TEST_FEATURES = pd.DataFrame(
    {
        'class': pd.Series(
            ['sky', 'person', 'building', 'person'],
            dtype=pd.CategoricalDtype(
                categories=('building', 'person', 'sky')
            ),
        ),
        'confidence': pd.Series([0.2, 0.5, 1, 0.8]),
    }
)


def test_feature_table_from_layer_with_properties_as_dataframe():
    feature_table = _FeatureTable.from_layer(properties=TEST_FEATURES)
    pd.testing.assert_frame_equal(feature_table.values, TEST_FEATURES)


@pytest.fixture
def feature_table():
    return _FeatureTable(TEST_FEATURES.copy(deep=True), num_data=4)


def test_feature_table_resize_smaller(feature_table: _FeatureTable):
    feature_table.resize(2)

    features = feature_table.values
    assert features.shape == (2, 2)
    np.testing.assert_array_equal(features['class'], ['sky', 'person'])
    np.testing.assert_array_equal(features['confidence'], [0.2, 0.5])


def test_feature_table_resize_larger(feature_table: _FeatureTable):
    expected_dtypes = feature_table.values.dtypes

    feature_table.resize(6)

    features = feature_table.values
    assert features.shape == (6, 2)
    np.testing.assert_array_equal(
        features['class'],
        ['sky', 'person', 'building', 'person', 'person', 'person'],
    )
    np.testing.assert_array_equal(
        features['confidence'],
        [0.2, 0.5, 1, 0.8, 0.8, 0.8],
    )
    np.testing.assert_array_equal(features.dtypes, expected_dtypes)


def test_feature_table_append(feature_table: _FeatureTable):
    to_append = pd.DataFrame(
        {
            'class': ['sky', 'building'],
            'confidence': [0.6, 0.1],
        }
    )

    feature_table.append(to_append)

    features = feature_table.values
    assert features.shape == (6, 2)
    np.testing.assert_array_equal(
        features['class'],
        ['sky', 'person', 'building', 'person', 'sky', 'building'],
    )
    np.testing.assert_array_equal(
        features['confidence'],
        [0.2, 0.5, 1, 0.8, 0.6, 0.1],
    )


def test_feature_table_remove(feature_table: _FeatureTable):
    feature_table.remove([1, 3])

    features = feature_table.values
    assert features.shape == (2, 2)
    np.testing.assert_array_equal(features['class'], ['sky', 'building'])
    np.testing.assert_array_equal(features['confidence'], [0.2, 1])


def test_feature_table_from_layer_with_custom_index():
    features = pd.DataFrame({'a': [1, 3], 'b': [7.5, -2.1]}, index=[1, 2])
    feature_table = _FeatureTable.from_layer(features=features)
    expected = features.reset_index(drop=True)
    pd.testing.assert_frame_equal(feature_table.values, expected)


def test_feature_table_from_layer_with_custom_index_and_num_data():
    features = pd.DataFrame({'a': [1, 3], 'b': [7.5, -2.1]}, index=[1, 2])
    feature_table = _FeatureTable.from_layer(features=features, num_data=2)
    expected = features.reset_index(drop=True)
    pd.testing.assert_frame_equal(feature_table.values, expected)


def test_feature_table_from_layer_with_unordered_pd_series_properties():
    properties = {
        'a': pd.Series([1, 3], index=[3, 4]),
        'b': pd.Series([7.5, -2.1], index=[1, 2]),
    }
    feature_table = _FeatureTable.from_layer(properties=properties, num_data=2)
    expected = pd.DataFrame({'a': [1, 3], 'b': [7.5, -2.1]}, index=[0, 1])
    pd.testing.assert_frame_equal(feature_table.values, expected)


def test_feature_table_from_layer_with_unordered_pd_series_features():
    features = {
        'a': pd.Series([1, 3], index=[3, 4]),
        'b': pd.Series([7.5, -2.1], index=[1, 2]),
    }
    feature_table = _FeatureTable.from_layer(features=features, num_data=2)
    expected = pd.DataFrame({'a': [1, 3], 'b': [7.5, -2.1]}, index=[0, 1])
    pd.testing.assert_frame_equal(feature_table.values, expected)


def test_feature_table_set_defaults_with_same_columns(feature_table):
    defaults = {'class': 'building', 'confidence': 1}
    assert feature_table.defaults['class'][0] != defaults['class']
    assert feature_table.defaults['confidence'][0] != defaults['confidence']

    feature_table.set_defaults(defaults)

    assert feature_table.defaults['class'][0] == defaults['class']
    assert feature_table.defaults['confidence'][0] == defaults['confidence']


def test_feature_table_set_defaults_with_extra_column(feature_table):
    defaults = {'class': 'building', 'confidence': 0, 'cat': 'kermit'}
    assert 'cat' not in feature_table.values.columns
    with pytest.raises(
        ValueError, match='extra columns not in feature values'
    ):
        feature_table.set_defaults(defaults)


def test_feature_table_set_defaults_with_missing_column(feature_table):
    defaults = {'class': 'building'}
    assert len(feature_table.values.columns) > 1
    with pytest.raises(
        ValueError, match='missing some columns in feature values'
    ):
        feature_table.set_defaults(defaults)


def test_register_label_attr_action(monkeypatch):
    monkeypatch.setattr(time, 'time', lambda: 1)

    class Foo(KeymapProvider):
        def __init__(self) -> None:
            super().__init__()
            self.value = 0

    foo = Foo()

    handler = KeymapHandler()
    handler.keymap_providers = [foo]

    @register_layer_attr_action(Foo, 'value desc', 'value', 'K')
    def set_value_1(x):
        x.value = 1

    assert handler.press_key('K')
    assert not handler.press_key('L')
    assert foo.value == 1
    assert handler.release_key('K')
    assert not handler.release_key('L')
    assert foo.value == 1

    foo.value = 0
    assert handler.press_key('K')
    assert foo.value == 1
    monkeypatch.setattr(time, 'time', lambda: 2)
    assert handler.release_key('K')
    assert foo.value == 0


@pytest.mark.parametrize(
    'dtype',
    [
        '>f4',  # big-endian float32 (non-native on little-endian machines)
        '>i2',  # big-endian int16  (non-native on little-endian machines)
    ],
)
def test_convert_to_uint8_non_native_byte_order(dtype):
    """convert_to_uint8 must not raise TypeError for non-native-endian arrays.

    np.multiply and np.maximum reject byte-order-qualified dtype arguments.
    Passing dtype=data.dtype to either ufunc when data has a non-native byte
    order raises TypeError. See https://github.com/napari/napari/issues/9144.
    """
    data = np.arange(6, dtype=dtype).reshape(2, 3)
    result = convert_to_uint8(data)
    assert result.dtype == np.uint8
