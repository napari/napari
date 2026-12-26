import gc
import weakref
from concurrent.futures import ThreadPoolExecutor
from threading import current_thread, main_thread

import numpy as np
import pint
import pytest
import xarray as xr

from napari.components import Dims
from napari.layers import Image, Labels
from napari.layers._scalar_field._slice import _ThumbnailPlaneCache
from napari.layers._scalar_field.scalar_field import ScalarFieldBase
from napari.settings import get_settings
from napari.utils._test_utils import (
    validate_all_params_in_docstring,
    validate_docstring_parent_class_consistency,
    validate_kwargs_sorted,
)
from napari.utils._units import units_conversion_factors


@pytest.fixture
def _enable_async(_fresh_settings, monkeypatch):
    monkeypatch.setattr(get_settings().experimental, 'async_', True)


def test_docstring():
    validate_all_params_in_docstring(ScalarFieldBase)
    validate_kwargs_sorted(ScalarFieldBase)
    validate_docstring_parent_class_consistency(
        ScalarFieldBase, skip=('data', 'ndim', 'multiscale')
    )


def test_single_scale_request_keeps_data_after_replacement():
    data = np.zeros((32, 32))
    layer = Image(data)
    request = layer._slicing_state._make_slice_request(Dims(ndim=2))

    layer.data = np.ones_like(data)

    response = request()
    np.testing.assert_array_equal(response.image.raw, data)
    assert response.thumbnail is response.image


class _RecordingArray:
    """Eager store that records indices and the threads of all reads.

    Like zarr or dask, indexing returns a copy, not a view of the store.
    """

    def __init__(self, array):
        self._array = array
        self.keys = []
        self.read_threads = []
        # LayerDataProtocol requires these as concrete attributes
        self.shape, self.dtype = array.shape, array.dtype
        self.ndim, self.size = array.ndim, array.size

    def __getitem__(self, key):
        self.keys.append(key)
        self.read_threads.append(current_thread())
        return np.array(self._array[key])

    def __array__(self, dtype=None, copy=None):
        self.read_threads.append(current_thread())
        array = np.asarray(self._array, dtype=dtype)
        return array.copy() if copy else array


def test_multiscale_slice_reads_only_the_visible_tile():
    """An eager store must read the visible tile with a single index.

    Indexing the displayed and non-displayed dims separately made eager
    stores materialize every plane before the crop was applied (#9515).
    """
    levels = [
        _RecordingArray(np.zeros((2, 3, 32 // 2**i, 32 // 2**i), np.uint8))
        for i in range(2)
    ]
    layer = Image(levels, multiscale=True)
    # set the private attribute: the public setter refreshes, which slices
    layer._data_level = 0
    corner_pixels = np.zeros((2, 4), dtype=int)
    corner_pixels[0, 2:] = 8
    corner_pixels[1, 2:] = 15
    layer.corner_pixels = corner_pixels

    dims = Dims(
        ndim=4,
        ndisplay=2,
        range=tuple((0, s - 1, 1) for s in levels[0].shape),
    )
    dims.set_point(0, 1)
    dims.set_point(1, 2)

    levels[0].keys.clear()  # drop reads made while constructing the layer
    response = layer._slicing_state._make_slice_request(dims)()

    assert response.image.view.shape == (8, 8)
    # one read: the two sliced dims and the tile crop in a single index
    assert levels[0].keys == [
        (slice(1, 2), slice(2, 3), slice(8, 16, 1), slice(8, 16, 1))
    ]


@pytest.mark.usefixtures('_enable_async')
@pytest.mark.parametrize('prefix', [(), (3,)], ids=['2d', 'nd'])
def test_thumbnail_read_deferred_to_slice_execution(prefix):
    data = [
        _RecordingArray(np.zeros(prefix + (64, 64), dtype=np.uint8)),
        _RecordingArray(np.ones(prefix + (32, 32), dtype=np.uint8)),
    ]
    layer = Image(data, multiscale=True)
    dims = Dims(ndim=layer.ndim)
    request = layer._slicing_state._make_slice_request(dims)

    assert not data[-1].read_threads

    with ThreadPoolExecutor(max_workers=1) as executor:
        response = executor.submit(request).result(timeout=5)
        next_request = layer._slicing_state._make_slice_request(dims)
        executor.submit(next_request).result(timeout=5)

    assert len(data[-1].read_threads) == 1
    assert data[-1].read_threads[0] is not main_thread()
    assert not data[0].read_threads
    np.testing.assert_array_equal(
        response.image.raw, data[-1]._array[(0,) * len(prefix)]
    )


def _random_levels(*shapes):
    rng = np.random.default_rng(0)
    return [
        _RecordingArray(rng.integers(0, 256, shape, dtype=np.uint8))
        for shape in shapes
    ]


@pytest.mark.usefixtures('_enable_async')
@pytest.mark.parametrize('channels', [(), (3,)], ids=['2d', 'rgb'])
@pytest.mark.parametrize('data_level', [0, 1])
def test_full_extent_2d_image_reused_as_thumbnail(channels, data_level):
    """A tile covering its whole level is read once and is the thumbnail."""
    data = _random_levels((64, 80) + channels, (32, 40) + channels)
    layer = Image(data, multiscale=True, rgb=bool(channels))
    layer._locked_data_level = data_level
    height, width = data[data_level].shape[:2]
    layer.corner_pixels = np.array([[0, 0], [height - 1, width - 1]])

    response = layer._slicing_state._make_slice_request(Dims(ndim=2))()

    assert response.thumbnail is response.image
    np.testing.assert_array_equal(response.image.raw, data[data_level]._array)
    assert len(data[data_level].read_threads) == 1
    assert not data[1 - data_level].read_threads


@pytest.mark.usefixtures('_enable_async')
@pytest.mark.parametrize('data_level', [0, 1])
def test_full_extent_nd_image_reused_as_thumbnail(data_level):
    data = _random_levels((5, 64, 80), (5, 32, 40))
    layer = Image(data, multiscale=True)
    layer._locked_data_level = data_level
    _, height, width = data[data_level].shape
    layer.corner_pixels = np.array([[0, 0, 0], [0, height - 1, width - 1]])
    dims = Dims(ndim=3, order=(0, 2, 1), range=((0, 4, 1),) * 3)
    dims.set_point(0, 2)

    response = layer._slicing_state._make_slice_request(dims)()

    assert response.thumbnail is response.image
    np.testing.assert_array_equal(
        response.image.raw, data[data_level]._array[2].T
    )
    assert len(data[data_level].read_threads) == 1
    assert not data[1 - data_level].read_threads


@pytest.mark.usefixtures('_enable_async')
@pytest.mark.parametrize('data_level', [0, 1])
def test_full_extent_thick_projection_reused_as_thumbnail(data_level):
    data = _random_levels((5, 64, 80), (5, 32, 40))
    layer = Image(data, multiscale=True, projection_mode='max')
    layer._locked_data_level = data_level
    _, height, width = data[data_level].shape
    layer.corner_pixels = np.array([[0, 0, 0], [0, height - 1, width - 1]])
    dims = Dims(ndim=3, range=((0, 4, 1),) * 3)
    dims.set_point(0, 2)
    dims.margin_left = dims.margin_right = (1, 0, 0)

    response = layer._slicing_state._make_slice_request(dims)()

    assert response.thumbnail is response.image
    np.testing.assert_array_equal(
        response.image.raw, data[data_level]._array[1:4].max(0)
    )
    assert len(data[data_level].read_threads) == 1
    assert not data[1 - data_level].read_threads


@pytest.mark.usefixtures('_enable_async')
@pytest.mark.parametrize('data_level', [0, 1])
def test_volume_reused_as_thumbnail(data_level):
    data = _random_levels((5, 64, 80), (5, 32, 40))
    layer = Image(data, multiscale=True)
    layer._locked_data_level = data_level  # selects the level in 3D too
    # volume display ignores the corners, so leave them empty
    layer.corner_pixels = np.zeros((2, 3), dtype=int)

    response = layer._slicing_state._make_slice_request(
        Dims(ndim=3, ndisplay=3)
    )()

    assert response.thumbnail is response.image
    np.testing.assert_array_equal(response.image.raw, data[data_level]._array)
    assert len(data[data_level].read_threads) == 1
    assert not data[1 - data_level].read_threads


@pytest.mark.parametrize(
    'order', [(0, 1), (0, 2, 1)], ids=['2d', 'nd-transposed']
)
@pytest.mark.parametrize('data_level', [0, 1])
def test_cropped_multiscale_image_keeps_full_thumbnail(order, data_level):
    ndim = len(order)
    prefix = (3,) * (ndim - 2)
    plane = (1,) * (ndim - 2)
    data = [
        np.arange(np.prod(prefix + s), dtype=np.uint16).reshape(prefix + s)
        for s in ((64, 80), (32, 40))
    ]
    layer = Image(data, multiscale=True)
    layer._data_level = data_level
    layer.corner_pixels = np.zeros((2, ndim), dtype=int)
    layer.corner_pixels[0, -2:] = (4, 6)
    layer.corner_pixels[1, -2:] = (11, 19)
    dims = Dims(ndim=ndim, order=order, point=plane + (0, 0))
    response = layer._slicing_state._make_slice_request(dims)()
    expected_image = data[data_level][plane][4:12, 6:20]
    expected_thumbnail = data[-1][plane]
    if order == (0, 2, 1):  # the displayed dims are transposed
        expected_image = expected_image.T
        expected_thumbnail = expected_thumbnail.T

    assert response.thumbnail is not response.image
    np.testing.assert_array_equal(response.image.raw, expected_image)
    np.testing.assert_array_equal(response.thumbnail.raw, expected_thumbnail)


@pytest.mark.parametrize('ndim', [2, 3])
def test_multiscale_request_keeps_data_after_replacement(ndim):
    """A request made before ``data`` is replaced reads the old data through
    the old cache, so it can't refill the new one."""
    prefix = (3,) if ndim == 3 else ()
    old = [np.zeros(prefix + (64, 64)), np.ones(prefix + (32, 32))]
    new = [np.zeros(prefix + (64, 64)), np.full(prefix + (32, 32), 2)]
    layer = Image(old, multiscale=True)
    layer._slicing_state._reset_thumbnail_plane_cache()  # so the old request reads
    dims = Dims(ndim=ndim)
    old_request = layer._slicing_state._make_slice_request(dims)

    with layer._block_refresh():  # keep the new cache empty
        layer.data = new
    old_response = old_request()  # finishes after the replacement
    new_response = layer._slicing_state._make_slice_request(dims)()

    plane = (0,) * len(prefix)
    np.testing.assert_array_equal(old_response.image.raw, old[-1][plane])
    np.testing.assert_array_equal(new_response.image.raw, new[-1][plane])


def test_thumbnail_level_refreshed_on_data_replacement():
    """Replacing layer.data with a different number of levels moves the
    thumbnail to the new coarsest level."""
    data1 = [np.zeros((64, 64)), np.zeros((32, 32))]
    data2 = [np.ones((90, 90)), np.ones((45, 45)), np.ones((22, 22))]

    layer = Image(data1, multiscale=True)
    assert (
        layer._slicing_state._make_slice_request(Dims(ndim=2)).thumbnail_level
        == 1
    )

    layer.data = data2
    request = layer._slicing_state._make_slice_request(Dims(ndim=2))
    assert request.thumbnail_level == 2  # new last level
    np.testing.assert_array_equal(request._thumbnail_plane(), data2[2])


def test_3d_display_does_not_cache_volume():
    """Volumes are never cached: the thumbnail cache only holds 2D planes."""
    levels = [
        np.zeros((8, 64, 64), np.uint8),
        _RecordingArray(np.ones((4, 32, 32), np.uint8)),
    ]
    layer = Image(levels, multiscale=True)
    dims = Dims(ndim=3, ndisplay=3)
    levels[1].read_threads.clear()  # drop reads made while constructing

    for _ in range(2):
        response = layer._slicing_state._make_slice_request(dims)()
        assert response.thumbnail is response.image

    assert len(levels[1].read_threads) == 2


@pytest.mark.parametrize('prefix', [(), (1,)], ids=['2d', 'singleton'])
def test_3d_display_caches_single_plane(prefix):
    """Planes shown in 3D (2D data, singleton dims) are cached, so slider
    moves of other layers don't re-read them."""
    levels = [
        np.zeros(prefix + (64, 64), np.uint8),
        _RecordingArray(np.ones(prefix + (32, 32), np.uint8)),
    ]
    layer = Image(levels, multiscale=True)
    dims = Dims(ndim=3, ndisplay=3)
    # drop the cache and reads from construction, which slices in 2D
    layer._slicing_state._reset_thumbnail_plane_cache()
    levels[1].read_threads.clear()

    for _ in range(2):
        response = layer._slicing_state._make_slice_request(dims)()
        np.testing.assert_array_equal(response.image.raw, levels[1]._array)

    assert len(levels[1].read_threads) == 1


@pytest.mark.parametrize(
    'prefix', [(), (1, 1, 1), (3,)], ids=['2d', 'singletons', 'nd']
)
def test_cropped_thumbnail_level_read_once(prefix):
    """Panning a cropped tile must not re-read the thumbnail level."""
    levels = [
        _RecordingArray(np.ones(prefix + (128, 128), np.uint8)),
        _RecordingArray(np.ones(prefix + (64, 64), np.uint8)),
    ]
    layer = Image(levels, multiscale=True)
    layer._data_level = 0
    ndim = layer.ndim
    dims = Dims(
        ndim=ndim,
        ndisplay=2,
        range=tuple((0, s - 1, 1) for s in levels[0].shape),
    )

    for start in (0, 16, 32):
        corner_pixels = np.zeros((2, ndim), dtype=int)
        corner_pixels[0, -2:] = start
        corner_pixels[1, -2:] = start + 31
        layer.corner_pixels = corner_pixels
        response = layer._slicing_state._make_slice_request(dims)()
        assert response.thumbnail is not response.image
        assert response.thumbnail.view.shape == (64, 64)

    # one read in total, none per pan
    assert len(levels[1].read_threads) == 1


# 'none' keys on ints for the not-displayed dims, 'max' on slices
@pytest.mark.parametrize('projection_mode', ['none', 'max'])
def test_thumbnail_plane_reread_on_dims_change(projection_mode):
    """Moving the dims point reads the new thumbnail plane."""
    levels = [
        np.arange(3 * 64 * 64, dtype=np.uint16).reshape(3, 64, 64),
        _RecordingArray(
            np.arange(3 * 32 * 32, dtype=np.uint16).reshape(3, 32, 32)
        ),
    ]
    layer = Image(levels, multiscale=True, projection_mode=projection_mode)
    # a cropped level-0 tile, so the thumbnail is read separately
    layer._data_level = 0
    corner_pixels = np.zeros((2, 3), dtype=int)
    corner_pixels[1, 1:] = 31
    layer.corner_pixels = corner_pixels
    dims = Dims(ndim=3, range=((0, 2, 1), (0, 63, 1), (0, 63, 1)))

    thumbnails = []
    for point in (0, 0, 2):
        dims.set_point(0, point)
        response = layer._slicing_state._make_slice_request(dims)()
        thumbnails.append(response.thumbnail.raw)

    assert len(levels[1].read_threads) == 2
    np.testing.assert_array_equal(thumbnails[0], levels[1]._array[0])
    np.testing.assert_array_equal(thumbnails[2], levels[1]._array[2])


@pytest.mark.parametrize(
    'changed',
    [
        {'level': 1},
        {'index': (slice(1, 2), slice(None), slice(1, None, 2))},
        {'mode': 'none'},
        {'axis': (1,)},
    ],
    ids=['level', 'index', 'mode', 'axis'],
)
def test_thumbnail_plane_cache_misses_when_any_key_input_changes(changed):
    levels = [
        _RecordingArray(np.arange(32).reshape(2, 4, 4)) for _ in range(2)
    ]
    cache = _ThumbnailPlaneCache(
        levels, lambda data, axis, mode: data.max(axis=axis)
    )
    base = {
        'level': 0,
        'index': (slice(0, 2), slice(None), slice(1, None, 2)),
        'mode': 'max',
        'axis': (0,),
    }

    plane = cache(**base)
    assert cache(**base) is plane
    assert levels[0].keys == [base['index']]

    cache(**(base | changed))
    assert len(levels[0].keys) + len(levels[1].keys) == 2


def test_coarsest_tile_cropped_from_one_plane_read():
    """Zoomed in at the coarsest level, the plane is read once, in a single
    index, and every tile is cropped from it (#9515)."""
    levels = [
        _RecordingArray(np.zeros((2, 3, 32 // 2**i, 32 // 2**i), np.uint8))
        for i in range(2)
    ]
    layer = Image(levels, multiscale=True)
    layer._data_level = 1
    dims = Dims(
        ndim=4,
        ndisplay=2,
        range=tuple((0, s - 1, 1) for s in levels[0].shape),
    )
    dims.set_point(0, 1)
    dims.set_point(1, 2)
    for level in levels:
        level.keys.clear()  # drop reads made while constructing the layer

    for start in (0, 4):  # pan
        corner_pixels = np.zeros((2, 4), dtype=int)
        corner_pixels[0, 2:] = start
        corner_pixels[1, 2:] = start + 7
        layer.corner_pixels = corner_pixels
        response = layer._slicing_state._make_slice_request(dims)()
        assert response.image.view.shape == (8, 8)

    assert levels[0].keys == []
    assert levels[1].keys == [
        (slice(1, 2), slice(2, 3), slice(None), slice(None))
    ]


def test_replacing_data_frees_old_levels_without_gc():
    """The plane cache must not hold replaced data in a reference cycle."""
    old = [np.zeros((64, 64)), np.zeros((32, 32))]
    layer = Image(old, multiscale=True)
    layer._slicing_state._make_slice_request(Dims(ndim=2))()  # fill the cache
    ref = weakref.ref(old[-1])
    del old

    gc.disable()
    try:
        layer.data = [np.ones((64, 64)), np.ones((32, 32))]
        assert ref() is None
    finally:
        gc.enable()


@pytest.mark.parametrize('Layer', [Image, Labels])
def test_data_setter_updates_transforms(Layer):
    """Replacing data with different ndim should expand transforms."""
    data_2d = np.zeros((10, 10), dtype=np.uint8)
    layer = Layer(data_2d, scale=(2, 3))
    assert layer.ndim == 2
    assert len(layer.scale) == 2

    data_3d = np.zeros((5, 10, 10), dtype=np.uint8)
    layer.data = data_3d
    assert layer.ndim == 3
    assert len(layer.scale) == 3


@pytest.mark.parametrize('Layer', [Image, Labels])
def test_invisible_layer_keeps_placeholder_rank_in_3d(Layer):
    """When ndisplay flips while the layer is invisible, the cached
    placeholder must still match ndisplay's rank, otherwise vispy crashes
    with "Volume visual needs a 3D array." when it later reads
    layer._data_view.
    """
    layer = Layer(np.zeros((4, 5, 6), dtype=np.uint8), visible=False)
    layer._slice_dims(Dims(ndim=3, ndisplay=3))
    assert layer._data_view.ndim == 3
    layer.visible = True
    layer.visible = False
    assert layer._data_view.ndim == 3


# ---------------------------------------------------------------------------
# locked_data_level tests
# ---------------------------------------------------------------------------

_MULTISCALE_SHAPES_2D = [(4000, 3000), (2000, 1500), (1000, 750), (500, 375)]
_MULTISCALE_SHAPES_3D = [(8, 40, 20), (4, 20, 10), (2, 10, 5)]


def _make_multiscale_2d():
    """2D multiscale data where each level has a distinct constant value."""
    return [
        np.full(s, fill_value=(i + 1) * 10, dtype=np.uint8)
        for i, s in enumerate(_MULTISCALE_SHAPES_2D)
    ]


def _make_multiscale_3d():
    """3D multiscale data where each level has a distinct constant value."""
    return [
        np.full(s, fill_value=(i + 1) * 10, dtype=np.uint8)
        for i, s in enumerate(_MULTISCALE_SHAPES_3D)
    ]


@pytest.mark.parametrize('Layer', [Image, Labels])
class TestLockedDataLevel:
    """Tests for the locked_data_level property on ScalarFieldBase."""

    def test_locked_data_level_property(self, Layer):
        """Default is None; setting valid/invalid values works correctly."""
        data = _make_multiscale_3d()
        layer = Layer(data, multiscale=True)

        assert layer.locked_data_level is None

        layer.locked_data_level = 1
        assert layer.locked_data_level == 1

        layer.locked_data_level = None
        assert layer.locked_data_level is None

        # Out-of-range values are silently ignored (e.g. for linked layers
        # where one layer may have fewer levels than another).
        layer.locked_data_level = 1
        layer.locked_data_level = len(data)
        assert layer.locked_data_level == 1  # unchanged

        layer.locked_data_level = -1
        assert layer.locked_data_level == 1  # unchanged

    def test_locked_data_level_reset_on_data_change(self, Layer):
        """Setting .data resets locked_data_level to None (auto)."""
        data = _make_multiscale_3d()
        layer = Layer(data, multiscale=True)

        # Lock to the last level
        layer.locked_data_level = len(data) - 1
        assert layer.locked_data_level == len(data) - 1

        # Replace with data that has fewer levels
        fewer_levels = data[:2]
        layer.data = fewer_levels

        # The old locked level would be out of range; it must be reset
        assert layer.locked_data_level is None


def test_locked_data_level_constructor():
    """locked_data_level can be set via the Image constructor."""
    data = _make_multiscale_3d()
    layer = Image(data, multiscale=True, locked_data_level=2)
    assert layer.locked_data_level == 2

    # Default (None) should also be safe
    layer2 = Image(data, multiscale=True)
    assert layer2.locked_data_level is None


def _draw_layer(layer, shape_threshold=(800, 600)):
    """Call ``_update_draw`` with a viewport that sees the full data extent."""
    displayed = layer._slice_input.displayed
    corner_pixels = layer._extent_data[:, displayed]
    layer._update_draw(
        scale_factor=1,
        corner_pixels_displayed=corner_pixels,
        shape_threshold=shape_threshold,
    )


@pytest.mark.parametrize('Layer', [Image, Labels])
class TestLockedDataLevelDraw:
    """Tests for locked_data_level interacting with the draw cycle.

    These call ``_update_draw`` and ``_slice_dims`` directly instead of
    going through a full Qt viewer, so they run in headless CI
    environments without Qt bindings.
    """

    def test_lock_overrides_auto_2d(self, Layer):
        """Locking to level 0 keeps full resolution even when the
        viewport is wide enough that auto would pick a coarser level."""
        data = _make_multiscale_2d()
        layer = Layer(data, multiscale=True)

        _draw_layer(layer)
        auto_level = layer.data_level
        assert auto_level > 0, 'sanity: auto should pick a coarser level'

        layer.locked_data_level = 0
        _draw_layer(layer)

        assert layer.data_level == 0

    def test_lock_overrides_auto_3d(self, Layer):
        """In 3D, auto defaults to the coarsest level; locking to 0
        should override that."""
        data = _make_multiscale_3d()
        layer = Layer(data, multiscale=True)

        layer._slice_dims(Dims(ndim=3, ndisplay=3))
        _draw_layer(layer)
        assert layer.data_level == len(data) - 1, (
            'sanity: 3D auto should pick coarsest'
        )

        layer.locked_data_level = 0
        _draw_layer(layer)

        assert layer.data_level == 0

    def test_unlock_restores_auto_2d(self, Layer):
        """Setting locked_data_level back to None restores automatic
        level selection in 2D."""
        data = _make_multiscale_2d()
        layer = Layer(data, multiscale=True)

        _draw_layer(layer)
        auto_level = layer.data_level

        layer.locked_data_level = 0
        _draw_layer(layer)
        assert layer.data_level == 0

        layer.locked_data_level = None
        _draw_layer(layer)
        assert layer.data_level == auto_level

    def test_unlock_restores_auto_3d(self, Layer):
        """Setting locked_data_level back to None restores coarsest-level
        default in 3D."""
        data = _make_multiscale_3d()
        layer = Layer(data, multiscale=True)

        layer._slice_dims(Dims(ndim=3, ndisplay=3))
        layer.locked_data_level = 0
        _draw_layer(layer)
        assert layer.data_level == 0

        layer.locked_data_level = None
        _draw_layer(layer)
        assert layer.data_level == len(data) - 1

    def test_ndisplay_transitions(self, Layer):
        """Lock and auto behaviour across 2D/3D switches."""
        data = _make_multiscale_3d()
        layer = Layer(data, multiscale=True)
        coarsest = len(data) - 1

        # -- auto 2D->3D: should pick coarsest
        _draw_layer(layer)
        layer._slice_dims(Dims(ndim=3, ndisplay=3))
        _draw_layer(layer)
        assert layer.data_level == coarsest

        # -- auto 3D->2D: should leave coarsest-level default behind
        layer._slice_dims(Dims(ndim=3, ndisplay=2))
        _draw_layer(layer)
        assert layer.data_level != coarsest

        # -- locked 2D->3D: lock should persist
        layer.locked_data_level = 0
        _draw_layer(layer)
        assert layer.data_level == 0

        layer._slice_dims(Dims(ndim=3, ndisplay=3))
        _draw_layer(layer)
        assert layer.data_level == 0

        # -- locked 3D->2D: lock should persist
        layer._slice_dims(Dims(ndim=3, ndisplay=2))
        _draw_layer(layer)
        assert layer.data_level == 0

    def test_locked_level_refreshes_on_stale_data_level(self, Layer):
        """_update_draw refreshes when _data_level drifts from locked."""
        data = _make_multiscale_3d()
        layer = Layer(data, multiscale=True)

        layer._slice_dims(Dims(ndim=3, ndisplay=3))
        layer.locked_data_level = 0
        _draw_layer(layer)
        assert layer.data_level == 0

        # Simulate _data_level drifting out of sync (e.g. internal reset)
        layer._data_level = len(data) - 1
        _draw_layer(layer)
        # _update_draw should have corrected it back to the locked level
        assert layer.data_level == 0

    def test_locked_level_loads_correct_data_3d(self, Layer):
        """Verify the actual pixel values match the locked level."""
        data = _make_multiscale_3d()
        layer = Layer(data, multiscale=True)

        layer._slice_dims(Dims(ndim=3, ndisplay=3))
        _draw_layer(layer)

        for level_idx in range(len(data)):
            expected_value = (level_idx + 1) * 10
            layer.locked_data_level = level_idx
            layer._slice_dims(Dims(ndim=3, ndisplay=3))
            view = layer._data_view
            assert np.all(view == expected_value), (
                f'Level {level_idx}: expected all {expected_value}, '
                f'got unique values {np.unique(view)}'
            )


def test_set_view_slice_3d_multiscale_corners_without_viewer():
    """Switching a multiscale layer to ndisplay=3 without a viewer
    (no _update_draw) must set corner_pixels and _data_level to the
    coarsest level so slicing produces correct 3D data.

    Regression test: without the fix, corner_pixels stayed at the 2D
    extent and _data_level was not updated, leading to wrong or empty
    slices.
    """
    data = [
        np.full((8, 40, 20), 10, dtype=np.uint8),
        np.full((4, 20, 10), 20, dtype=np.uint8),
        np.full((2, 10, 5), 30, dtype=np.uint8),
    ]
    layer = Image(data, multiscale=True)

    dims_3d = Dims(ndim=3, ndisplay=3)
    layer._slice_dims(dims_3d)

    coarsest = len(data) - 1
    assert layer.data_level == coarsest, (
        f'Expected data_level={coarsest}, got {layer.data_level}'
    )

    expected_shape = np.array(data[coarsest].shape)
    corners = layer.corner_pixels
    actual_extent = corners[1, :] - corners[0, :] + 1
    np.testing.assert_array_equal(
        actual_extent,
        expected_shape,
        err_msg=(
            'corner_pixels should span the full coarsest level '
            'when switching to 3D without a viewer'
        ),
    )


class TestXarrayMetadataInit:
    def test_xarray_image_all_metadata(self):
        """Image inherits axis_labels, scale, translate, units from DataArray."""
        data = xr.DataArray(
            np.random.random((3, 10, 15)),
            dims=['z', 'y', 'x'],
            coords={
                'z': ('z', [10, 15, 20], {'units': 'microns'}),
                'y': ('y', np.arange(100, 110).astype(float), {'units': 'mm'}),
                'x': ('x', np.arange(200, 215).astype(float)),
            },
        )
        layer = Image(data)
        assert layer.axis_labels == ('z', 'y', 'x')
        np.testing.assert_allclose(layer.scale, [5.0, 1.0, 1.0])
        np.testing.assert_allclose(layer.translate, [10.0, 100.0, 200.0])
        assert str(layer.units[0]) == 'micron'
        assert str(layer.units[1]) == 'millimeter'
        assert str(layer.units[2]) == 'pixel'

    @pytest.mark.parametrize(
        ('rgb', 'expected_ndim', 'expected_axis_labels'),
        [
            (None, 2, ('y', 'x')),
            (True, 2, ('y', 'x')),
            (False, 3, ('y', 'x', 'channel')),
        ],
    )
    def test_xarray_rgb_metadata(
        self, rgb, expected_ndim, expected_axis_labels
    ):
        """RGB channel dimensions are excluded only when rgb is enabled."""
        data = xr.DataArray(
            np.zeros((64, 64, 3)),
            dims=['y', 'x', 'channel'],
            coords={
                'y': np.arange(64),
                'x': np.arange(64),
                'channel': np.arange(3),
            },
        )
        layer = Image(data, rgb=rgb)
        assert layer.ndim == expected_ndim
        assert layer.axis_labels == expected_axis_labels
        assert len(layer.scale) == expected_ndim
        assert len(layer.translate) == expected_ndim
        assert len(layer.units) == expected_ndim

    def test_xarray_labels_gets_metadata(self):
        """Labels inherits axis_labels from DataArray dims (no coords)."""
        data = xr.DataArray(
            np.random.randint(0, 5, (5, 10, 15)), dims=['z', 'y', 'x']
        )
        layer = Labels(data)
        assert layer.axis_labels == ('z', 'y', 'x')

    def test_xarray_explicit_overrides(self):
        """Explicit axis_labels, scale, units override auto-inheritance."""
        data = xr.DataArray(
            np.random.random((10, 15)),
            dims=['y', 'x'],
            coords={
                'y': [0, 2, 4, 6, 8, 10, 12, 14, 16, 18],
                'x': list(range(15)),
            },
        )
        layer = Image(
            data,
            axis_labels=('row', 'col'),
            scale=(3.0, 3.0),
            translate=(5.0, 5.0),
            units=('mm', 'mm'),
        )
        assert layer.axis_labels == ('row', 'col')
        np.testing.assert_allclose(layer.scale, [3.0, 3.0])
        np.testing.assert_allclose(layer.translate, [5.0, 5.0])
        assert str(layer.units[0]) == 'millimeter'

    def test_xarray_multiscale_list(self):
        """List of xarrays (multiscale) inherits metadata from first level."""
        da_full = xr.DataArray(
            np.random.random((10, 20)),
            dims=['y', 'x'],
            coords={
                'y': (
                    'y',
                    np.arange(100, 110).astype(float),
                    {'units': 'microns'},
                ),
                'x': ('x', np.arange(200, 220).astype(float)),
            },
        )
        da_half = xr.DataArray(np.random.random((5, 10)), dims=['y', 'x'])
        layer = Image([da_full, da_half], multiscale=True)
        assert layer.axis_labels == ('y', 'x')
        np.testing.assert_allclose(layer.scale, [1.0, 1.0])
        np.testing.assert_allclose(layer.translate, [100.0, 200.0])
        assert str(layer.units[0]) == 'micron'

    def test_xarray_datetime_coords(self):
        """Datetime coords get a real time unit, scale and translate."""
        data = xr.DataArray(
            np.random.random((3, 10, 15)),
            dims=['time', 'y', 'x'],
            coords={
                'time': np.array(
                    ['2013-01-01', '2013-01-02', '2013-01-03'],
                    dtype='datetime64[ns]',
                ),
                'y': ('y', np.arange(100, 110).astype(float)),
                'x': ('x', np.arange(200, 215).astype(float)),
            },
        )
        layer = Image(data)
        assert layer.axis_labels == ('time', 'y', 'x')
        np.testing.assert_allclose(layer.scale, [1.0, 1.0, 1.0])
        np.testing.assert_allclose(layer.translate, [15706.0, 100.0, 200.0])
        assert str(layer.units[0]) == 'day'


def _dims_range(layer):
    """Dims range covering the layer extent in world coordinates."""
    return tuple(
        (float(lo), float(hi), 1.0)
        for lo, hi in layer._extent_world_augmented.T
    )


@pytest.mark.parametrize(
    'kwargs, is_affine',
    [
        ({}, False),
        ({'rotate': (0, 0, 30)}, False),
        ({'rotate': (30, 0, 0)}, True),
        ({'shear': (2, 0, 0)}, True),
        # ths shear below creates a situation in which the slices are
        # axis-aligned but whose offset should appear to shift as slicing
        # through z happens
        (
            {
                'affine': np.array(
                    [
                        [1.0, 0.0, 0.0, 0.0],
                        [0.5, 1.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0, 0.0],
                        [0.0, 0.0, 0.0, 1.0],
                    ]
                )
            },
            True,
        ),
    ],
    ids=[
        'identity',
        'in-plane-rotate',
        'out-of-plane-rotate',
        'shear-tilted-planes',
        'shear-world-shift',
    ],
)
def test_slice_response_is_affine_flag(kwargs, is_affine):
    """Only tilted planes and planes whose world position shifts with the
    slice point are resampled through the affine path; the orthogonal path
    handles axis-aligned planes at a slider-independent world position."""
    layer = Image(np.zeros((16, 32, 32)), **kwargs)
    dims = Dims(ndim=3, ndisplay=2, range=_dims_range(layer))
    response = layer._slicing_state._make_slice_request(dims)()
    assert response.is_affine_slice is is_affine


def _marker_data_position(response, channel=None):
    """Recover the data coordinates of the single bright voxel from a
    slice response by (i) extracting it subpixel position as the centroid of
    the bright pixels, and (ii) mapping the centroid back through the
    response's tile_to_data transform.
    For RGB responses, the blob is searched in the given channel only.
    """
    view = np.asarray(response.image.view)
    if channel is not None:
        view = view[..., channel]
    view_finite = np.where(np.isfinite(view), view, 0)
    mask = view_finite > 0
    rows, cols = np.nonzero(mask)
    weights = view_finite[mask]
    position = np.array(
        [np.average(rows, weights=weights), np.average(cols, weights=weights)]
    )
    full = np.zeros(response.slice_input.ndim)
    full[response.slice_input.displayed] = position
    recovered = response.tile_to_data(full)
    return np.array([recovered[d] for d in response.slice_input.displayed])


@pytest.mark.parametrize(
    'projection_mode, margins',
    [('none', 0.0), ('max', 2.5), ('mean', 2.5)],
)
def test_affine_slice_resolves_marker_data_position(projection_mode, margins):
    """A single bright voxel is sampled at its own data position: the
    intensity centroid of its blob in the slice, mapped back through
    tile_to_data, recovers the voxel coordinates."""
    data = np.zeros((16, 64, 64), dtype=np.float32)
    marker = (8, 32, 32)
    data[marker] = 1
    layer = Image(
        data,
        rotate=(30, 0, 0),
        projection_mode=projection_mode,
        interpolation2d='linear',
    )
    dims = Dims(ndim=3, ndisplay=2, range=_dims_range(layer))
    dims.set_point(0, layer._data_to_world(marker)[0])
    if margins:
        dims.margin_left = (margins,) * layer.ndim
        dims.margin_right = (margins,) * layer.ndim

    response = layer._slicing_state._make_slice_request(dims)()

    assert response.is_affine_slice
    displayed = response.slice_input.displayed
    np.testing.assert_allclose(
        _marker_data_position(response),
        [marker[d] for d in displayed],
        atol=0.1,  # within a tenth of a pixel
        rtol=0,
    )


def test_affine_slice_samples_rgb_channels_independently():
    """An RGB layer is resampled with a channel-independent affine transform:
    the marker of every channel must appear at its own data position in its
    own channel only."""
    data = np.zeros((64, 64, 64, 3), dtype=np.float32)
    markers = [(32, 32, 32), (32, 40, 24), (32, 24, 40)]
    for channel, marker in enumerate(markers):
        data[marker + (channel,)] = 1
    # Shear from a non-displayed data axis into a displayed world axis.
    # This keeps the data planes axis-aligned, so all three markers share the
    # sampled plane, while the layer still takes the affine resampling path.
    affine = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    layer = Image(data, affine=affine, interpolation2d='linear', rgb=True)
    dims = Dims(ndim=3, ndisplay=2, range=_dims_range(layer))
    # all markers lie in the same data plane along the non-displayed axis
    dims.set_point(0, layer._data_to_world(markers[0])[0])

    response = layer._slicing_state._make_slice_request(dims)()

    assert response.is_affine_slice
    assert response.image.view.shape[-1] == 3
    displayed = response.slice_input.displayed
    for channel, marker in enumerate(markers):
        np.testing.assert_allclose(
            _marker_data_position(response, channel=channel),
            [marker[d] for d in displayed],
            atol=0.1,  # within a tenth of a pixel
            rtol=0,
        )


@pytest.mark.parametrize(
    ('projection_mode', 'margins'),
    [('none', 0.0), ('mean', 2.0), ('max', 2.0)],
)
def test_affine_slice_rgb_matches_per_channel(projection_mode, margins):
    """Affine sampling of an RGB layer matches sampling each channel as a
    grayscale layer, both without projection and with a thick slab."""
    rng = np.random.default_rng(0)
    data = rng.random((64, 64, 64, 3), dtype=np.float32)
    layer = Image(
        data,
        rotate=(30, 0, 0),
        projection_mode=projection_mode,
        interpolation2d='linear',
        rgb=True,
    )
    dims = Dims(ndim=3, ndisplay=2, range=_dims_range(layer))
    dims.set_point(0, float(np.mean(layer._extent_world_augmented[:, 0])))
    
    if margins:
        dims.margin_left = (margins,) * layer.ndim
        dims.margin_right = (margins,) * layer.ndim

    response = layer._slicing_state._make_slice_request(dims)()

    assert response.is_affine_slice
    assert response.image.view.shape[-1] == data.shape[-1]
    
    for channel in range(data.shape[-1]):
        channel_layer = Image(
            data[..., channel],
            rotate=(30, 0, 0),
            projection_mode=projection_mode,
            interpolation2d='linear',
        )
        channel_response = channel_layer._slicing_state._make_slice_request(
            dims
        )()
        
        assert channel_response.is_affine_slice
        
        np.testing.assert_allclose(
            response.image.view[..., channel],
            channel_response.image.view,
            atol=1e-6,
            rtol=0,
            equal_nan=True,
        )


def test_affine_slice_units_invariance():
    """The same physical scene slices identically regardless of the units it
    is expressed in."""
    # "weird" shape to make test slightly more general
    data = np.zeros((31, 41, 59), dtype=np.float32)
    marker_position_in_data = (16, 32, 32)
    data[marker_position_in_data] = 1
    layer = Image(data, rotate=(30, 0, 0), interpolation2d='linear')
    layer.units = ('micrometer',) * 3
    marker_position_in_world = layer._data_to_world(
        np.array(marker_position_in_data, dtype=np.float32)
    )
    reg = pint.get_application_registry()
    responses = []
    for dims_units in ((reg.micrometer,) * 3, (reg.millimeter,) * 3):
        # mimics what is done in _make_sampling_slice
        factors = units_conversion_factors(layer.units, dims_units)
        dims = Dims(
            ndim=3,
            ndisplay=2,
            range=tuple(
                (float(lo * f), float(hi * f), 1.0)
                for (lo, hi), f in zip(
                    layer._extent_world_augmented.T, factors
                )
            ),
            units=dims_units,
            point=tuple(marker_position_in_world * factors),
        )
        response = layer._slicing_state._make_slice_request(dims)()
        assert response.is_affine_slice
        responses.append(response)

    # testing for this condition using the "weird" shape suggested
    # introducting the epsilon in the ceil operation in _make_sampling_slice
    assert responses[0].image.view.shape == responses[1].image.view.shape

    np.testing.assert_allclose(
        responses[0].image.view, responses[1].image.view, atol=1e-6, rtol=0
    )
