from unittest.mock import Mock

import numpy as np
import numpy.testing as npt
import pint
import pytest

from napari.layers.base import LayerLock
from napari.layers.base._test_util_sample_layer import SampleLayer

REG = pint.get_application_registry()


@pytest.mark.parametrize(
    ('units', 'expected'),
    [
        (('nm', 'nm'), (REG.nm, REG.nm)),
        ((REG.nm, REG.nm), (REG.nm, REG.nm)),
        ('nm', (REG.nm, REG.nm)),
        (None, (REG.pixel, REG.pixel)),
        ((None, None), (REG.pixel, REG.pixel)),
        ((None, 'nm'), (REG.pixel, REG.nm)),
    ],
)
def test_assign_units(units, expected):
    layer = SampleLayer(np.empty((10, 10)), units=['mm', 'mm'])
    mock = Mock()
    layer.events.units.connect(mock)
    layer.units = units
    assert layer.units == expected
    mock.assert_called_once()


def test_no_emmit_on_identical_units():
    layer = SampleLayer(np.empty((10, 10)))
    mock = Mock()
    layer.events.units.connect(mock)
    layer.units = ('nm', 'nm')
    assert layer.units == (REG.nm, REG.nm)
    mock.assert_called_once()

    layer.units = ('nm', REG.nm)
    mock.assert_called_once()

    layer.units = (REG.nm, REG.nm)
    mock.assert_called_once()


def test_exception_on_invalid_units():
    layer = SampleLayer(np.empty((10, 10)))
    with pytest.raises(ValueError, match='Could not find unit'):
        layer.units = ('ugh', 'ugh')

    with pytest.raises(ValueError, match='Could not find unit'):
        layer.units = (1, 1)

    with pytest.raises(ValueError, match='Could not find unit'):
        layer.units = 1


def test_units_constructor():
    layer = SampleLayer(np.empty((10, 10)), units=('nm', 'nm'))
    assert layer.units == (REG.nm, REG.nm)

    layer = SampleLayer(np.empty((10, 10)), units=(REG.mm, REG.mm))
    assert layer.units == (REG.mm, REG.mm)

    layer = SampleLayer(np.empty((10, 10)), units=('mm', 'mm'))
    assert layer.units == (REG.mm, REG.mm)

    layer = SampleLayer(np.empty((10, 10)), units=None)
    assert layer.units == (REG.pixel, REG.pixel)


def test_assign_units_error():
    layer = SampleLayer(np.empty((10, 10)))
    with pytest.raises(ValueError, match='must have length ndim'):
        layer.units = ('m', 'm', 'm')

    with pytest.raises(ValueError, match='Could not find unit'):
        layer.units = ('ugh', 'ugh')

    with pytest.raises(ValueError, match='Could not find unit'):
        SampleLayer(np.empty((10, 10)), units=('ugh', 'ugh'))

    with pytest.raises(ValueError, match='must have length ndim'):
        SampleLayer(np.empty((10, 10)), units=('m', 'm', 'm'))


def test_axis_labels_assign():
    layer = SampleLayer(np.empty((10, 10)))
    mock = Mock()
    layer.events.axis_labels.connect(mock)
    assert layer.axis_labels == ('-2', '-1')

    layer.axis_labels = ('x', 'y')
    mock.assert_called_once()
    mock.reset_mock()

    assert layer.axis_labels == ('x', 'y')

    layer.axis_labels = ('x', 'y')
    mock.assert_not_called()

    layer.axis_labels = None
    mock.assert_called_once()
    assert layer.axis_labels == ('-2', '-1')


def test_axis_labels_constructor():
    layer = SampleLayer(np.empty((10, 10)), axis_labels=('x', 'y'))
    assert layer.axis_labels == ('x', 'y')

    layer = SampleLayer(np.empty((10, 10)), axis_labels=None)
    assert layer.axis_labels == ('-2', '-1')


def test_axis_labels_error():
    layer = SampleLayer(np.empty((10, 10)))
    with pytest.raises(ValueError, match='must have length ndim'):
        layer.axis_labels = ('x', 'y', 'z')

    with pytest.raises(ValueError, match='must have length ndim'):
        SampleLayer(np.empty((10, 10)), axis_labels=('x', 'y', 'z'))


def test_non_visible_mode():
    layer = SampleLayer(np.empty((10, 10)))
    layer.mode = 'transform'

    # change layer visibility and check the layer mode gets updated
    layer.visible = False
    assert layer.mode == 'pan_zoom'
    layer.visible = True
    assert layer.mode == 'transform'


def test_world_to_displayed_data_normal_3D():
    layer = SampleLayer(np.empty((10, 10, 10)))
    layer.scale = (1, 3, 2)

    normal_vector = [0, 1, 1]

    expected_transformed_vector = [0, 3 * (13**0.5) / 13, 2 * (13**0.5) / 13]

    transformed_vector = layer._world_to_displayed_data_normal(
        normal_vector, dims_displayed=[0, 1, 2]
    )

    assert np.allclose(transformed_vector, expected_transformed_vector)


def test_world_to_displayed_data_normal_4D():
    layer = SampleLayer(np.empty((10, 10, 10, 10)))
    layer.scale = (1, 3, 2, 1)

    normal_vector = [0, 1, 1]

    expected_transformed_vector = [0, 3 * (13**0.5) / 13, 2 * (13**0.5) / 13]

    transformed_vector = layer._world_to_displayed_data_normal(
        normal_vector, dims_displayed=[0, 1, 2]
    )

    assert np.allclose(transformed_vector, expected_transformed_vector)


def test_invalidate_extent_scale():
    """Test that the extent is invalidated when the data changes."""
    layer = SampleLayer(np.empty((10, 10)))
    npt.assert_array_equal(layer.extent.step, (1, 1))
    with layer._block_refresh():
        layer.scale = (2, 2)
    npt.assert_array_equal(layer.extent.step, (2, 2))


def test_invalidate_extent_units():
    """Test that the extent is invalidated when the data changes."""
    # commented lines required 7889 and should be uncomment later
    layer = SampleLayer(np.empty((10, 10)))
    # px = pint.get_application_registry().pixel
    # mm = pint.get_application_registry().mm
    # npt.assert_array_equal(layer.extent.units, (px, px))
    with layer._block_refresh():
        layer.units = ('mm', 'mm')
    # npt.assert_array_equal(layer.extent.units, (mm, mm))


def test_invalidate_extent_translate():
    """Test that the extent is invalidated when the data changes."""
    layer = SampleLayer(np.empty((10, 10)))
    npt.assert_array_equal(layer.extent.world[0], (0, 0))
    with layer._block_refresh():
        layer.translate = (1, 1)
    npt.assert_array_equal(layer.extent.world[0], (1, 1))


def test_invalidate_extent_rotate():
    """Test that the extent is invalidated when the data changes."""
    layer = SampleLayer(np.empty((10, 20)))
    npt.assert_array_equal(layer.extent.world, [[0, 0], [9, 19]])
    with layer._block_refresh():
        layer.rotate = 90
    npt.assert_almost_equal(layer.extent.world, [[-19, 0], [0, 9]])


def test_invalidate_extent_affine():
    """Test that the extent is invalidated when the data changes."""
    layer = SampleLayer(np.empty((10, 20)))
    npt.assert_array_equal(layer.extent.world, [[0, 0], [9, 19]])
    with layer._block_refresh():
        layer.affine = [[2, 0, 0], [0, 2, 0], [0, 0, 1]]
    npt.assert_array_equal(layer.extent.world, [[0, 0], [18, 38]])


def test_invalidate_extent_shear():
    """Test that the extent is invalidated when the data changes."""
    layer = SampleLayer(np.empty((10, 20)))
    npt.assert_array_equal(layer.extent.world, [[0, 0], [9, 19]])
    with layer._block_refresh():
        layer.shear = [1]
    npt.assert_array_equal(layer.extent.world, [[0, 0], [28, 19]])


def test_get_ray_intersections_anisotropic():
    """Regression test for #8285.

    With highly anisotropic data (small z, large y/x) the old
    face-detection approach failed to identify both bounding-box faces,
    causing a TypeError.  The slab-based intersection now handles
    arbitrary aspect ratios and returns valid intersection points.
    """
    data = np.zeros((5, 5000, 5000))
    layer = SampleLayer(data)

    # Position and direction from the original issue traceback.
    position = np.array([5.10589, 3717.37829, 3671.51104])
    view_direction = np.array([-1.97862e-04, -6.36407e-01, 7.71354e-01])
    dims_displayed = [0, 1, 2]

    # The ray does intersect the bounding box, so we expect valid points
    start_point, end_point = layer.get_ray_intersections(
        position,
        view_direction=view_direction,
        dims_displayed=dims_displayed,
        world=False,
    )
    assert start_point is not None
    assert end_point is not None
    # Both points should lie on the bounding box faces
    bb_min = np.array([0, 0, 0])
    bb_max = np.array([6, 5001, 5001])  # extent is shape + 1
    for pt in (start_point, end_point):
        assert np.all(pt >= bb_min - 1e-6)
        assert np.all(pt <= bb_max + 1e-6)


def test_get_ray_intersections_miss():
    """Ray that misses the bounding box entirely returns (None, None)."""
    data = np.zeros((5, 5, 5))
    layer = SampleLayer(data)

    # Position far outside, direction pointing away
    position = np.array([100.0, 100.0, 100.0])
    view_direction = np.array([1.0, 0.0, 0.0])
    dims_displayed = [0, 1, 2]

    start_point, end_point = layer.get_ray_intersections(
        position,
        view_direction=view_direction,
        dims_displayed=dims_displayed,
        world=False,
    )
    assert start_point is None
    assert end_point is None


def test_layer_locked_default():
    layer = SampleLayer(np.empty((10, 10)))
    assert layer.locked is LayerLock.NONE
    assert not layer.locked


def test_layer_locked_setter():
    layer = SampleLayer(np.empty((10, 10)))
    mock = Mock()
    layer.events.locked.connect(mock)
    layer.locked = True
    mock.assert_called_once()
    assert layer.locked is LayerLock.ALL
    mock.reset_mock()
    layer.locked = True  # same value should not re-emit
    mock.assert_not_called()


def test_layer_locked_not_in_base_state():
    """locked is not in _get_base_state to avoid TypeError on layer conversion."""
    layer = SampleLayer(np.empty((10, 10)))
    layer.locked = True
    state = layer._get_base_state()
    assert 'locked' not in state


def test_layer_locked_constructor():
    layer = SampleLayer(np.empty((10, 10)), locked=True)
    assert layer.locked is LayerLock.ALL


def test_layer_locked_accepts_flag():
    """Setter accepts LayerLock values and bool, both round-trip."""
    layer = SampleLayer(np.empty((10, 10)))
    layer.locked = LayerLock.DELETION
    assert layer.locked is LayerLock.DELETION
    assert bool(layer.locked) is True
    layer.locked = LayerLock.NONE
    assert layer.locked is LayerLock.NONE
    assert bool(layer.locked) is False
    layer.locked = True
    assert layer.locked is LayerLock.ALL
    layer.locked = False
    assert layer.locked is LayerLock.NONE


def test_loaded_event():
    """layer.events.loaded fires when the loaded state changes."""
    layer = SampleLayer(np.empty((10, 10)))
    mock = Mock()
    layer.events.loaded.connect(mock)

    layer._slicing_state._set_unloaded_slice_id(1)
    layer._slicing_state._update_loaded_slice_id(1)
    assert mock.call_count == 2


@pytest.mark.parametrize(
    ('scale', 'translate', 'vector', 'expected_ray'),
    [
        (
            (800_000.0, 2.0, 2.0),
            (1.3e18, -88.0, 0.0),
            (-1.0, 0.0, 0.0),
            (-1.0, 0.0, 0.0),
        ),
        (
            (2.6e15, 2.0, 2.0),
            (-6.8e17, -88.0, 0.0),
            (-0.5, -0.5, 0.5),
            (
                -1.923076923076923e-16 / np.hypot(0.25, 0.25),
                -(0.5**0.5),
                0.5**0.5,
            ),
        ),
    ],
)
def test_world_to_data_ray_large_scale_and_translate(
    scale, translate, vector, expected_ray
):
    """Direction rays should not suffer cancellation under large translations."""
    layer = SampleLayer(
        np.empty((10, 10, 10)), scale=scale, translate=translate
    )

    ray = layer._world_to_data_ray(vector)
    npt.assert_allclose(ray, expected_ray, rtol=1e-12, atol=1e-18)
    npt.assert_allclose(np.linalg.norm(ray), 1.0)

    displayed_ray = layer._world_to_displayed_data_ray(vector, [0, 1, 2])
    npt.assert_allclose(displayed_ray, expected_ray, rtol=1e-12, atol=1e-18)


def test_world_to_data_ray_4d_and_rotated():
    """Verify 4D padding, rotation, and extreme translation handling."""
    layer = SampleLayer(
        np.empty((5, 10, 10, 10)),
        scale=(1e12, 800_000.0, 2.0, 2.0),
        translate=(1e18, 1e15, -10.0, 20.0),
        rotate=30.0,  # rotates the last 2 axes
    )
    vec_3d = np.array([-1.0, 0.5, 0.5])
    ray = layer._world_to_data_ray(vec_3d)

    expected = np.linalg.solve(
        layer._transforms[1:].simplified.linear_matrix,
        np.array([0.0, -1.0, 0.5, 0.5]),
    )
    expected /= np.linalg.norm(expected)
    npt.assert_allclose(ray, expected)


def test_world_to_data_ray_slice_shear_negative_scale_and_affine():
    """Verify trailing vector slicing, shear, negative scale, and affine."""
    from napari.utils.transforms import Affine

    layer = SampleLayer(
        np.empty((10, 10, 10)),
        scale=(-2.0, 800_000.0, 4.0),
        translate=(1.3e18, -50.0, 25.0),
        shear=[0.5, 0.0, 0.25],
        affine=Affine(
            scale=(1.0, 2.0, 1.0),
            rotate=(0.0, 20.0, 0.0),
            translate=(1e12, 0.0, 0.0),
            ndim=3,
        ),
    )
    # 4D world vector on 3D layer slices trailing 3 components.
    vec_4d = np.array([99.0, -1.0, 0.5, 0.25])
    ray = layer._world_to_data_ray(vec_4d)

    expected = np.linalg.solve(
        layer._transforms[1:].simplified.linear_matrix,
        vec_4d[-3:],
    )
    expected /= np.linalg.norm(expected)
    npt.assert_allclose(ray, expected)

    # Permuted non-zero displayed projection.
    perm_ray = layer._world_to_displayed_data_ray(vec_4d, [2, 0])
    expected_perm = expected[[2, 0]]
    expected_perm /= np.linalg.norm(expected_perm)
    npt.assert_allclose(perm_ray, expected_perm)


def test_world_to_data_ray_non_affine_fallback():
    """Fallback handles non-Affine transforms that lack linear_matrix."""
    from napari.utils.transforms import ScaleTranslate

    layer = SampleLayer(np.empty((10, 10, 10)))
    layer._transforms[1] = ScaleTranslate(scale=(2.0, 4.0, 1.0))

    ray = layer._world_to_data_ray([2.0, 4.0, 0.0])
    npt.assert_allclose(ray, [1.0 / 2**0.5, 1.0 / 2**0.5, 0.0])


def test_get_ray_intersections_large_scale_and_translate():
    """Ray intersection in world coords works when translate >> 1."""
    layer = SampleLayer(
        np.empty((10, 10, 10)),
        scale=(800_000.0, 2.0, 2.0),
        translate=(1.3e18, -88.0, 0.0),
    )
    # Ray along axis 0 at center of spatial box in world coordinates
    start_pt, end_pt = layer.get_ray_intersections(
        position=(1.3e18, -78.0, 10.0),
        view_direction=(-1.0, 0.0, 0.0),
        dims_displayed=[0, 1, 2],
        world=True,
    )
    assert start_pt is not None
    assert end_pt is not None
    npt.assert_allclose(start_pt, [10.0, 5.0, 5.0])
    npt.assert_allclose(end_pt, [0.0, 5.0, 5.0])


def test_world_to_ray_zero_norm_safe():
    """Zero rays and orthogonal projections return zeros without warnings."""
    layer = SampleLayer(np.empty((10, 10, 10)), scale=(800_000.0, 1.0, 1.0))

    npt.assert_array_equal(
        layer._world_to_data_ray([0.0, 0.0, 0.0]), [0.0, 0.0, 0.0]
    )
    npt.assert_array_equal(
        layer._world_to_displayed_data_ray(
            [1.0, 0.0, 0.0], dims_displayed=[1, 2]
        ),
        [0.0, 0.0],
    )
    npt.assert_array_equal(
        layer._world_to_displayed_data_normal(
            [0.0, 0.0, 0.0], dims_displayed=[0, 1, 2]
        ),
        [0.0, 0.0, 0.0],
    )
