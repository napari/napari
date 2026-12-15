from itertools import permutations

import numpy as np
import numpy.testing as npt
import pytest
from pint import get_application_registry

from napari._vispy._tests.utils import vispy_image_scene_size
from napari._vispy.layers.image import VispyImageLayer
from napari._vispy.utils.qt_font import FontInfo
from napari._vispy.utils.visual import create_vispy_overlay
from napari.components.dims import Dims
from napari.components.overlays import BoundingBoxOverlay
from napari.components.viewer_model import ViewerModel
from napari.layers import Image


@pytest.mark.parametrize('order', list(permutations((0, 1, 2))))
def test_3d_slice_of_2d_image_with_order(order):
    """See https://github.com/napari/napari/issues/4926

    We define a non-isotropic shape and scale that combined properly
    with any order should make a small square when displayed in 3D.
    """
    image = Image(np.zeros((4, 2)), scale=(1, 2))
    vispy_image = VispyImageLayer(image, font_info=FontInfo())

    image._slice_dims(Dims(ndim=3, ndisplay=3, order=order))

    scene_size = vispy_image_scene_size(vispy_image)
    np.testing.assert_array_equal((4, 4, 1), scene_size)


@pytest.mark.parametrize('order', list(permutations((0, 1, 2))))
def test_2d_slice_of_3d_image_with_order(order):
    """See https://github.com/napari/napari/issues/4926

    We define a non-isotropic shape and scale that combined properly
    with any order should make a small square when displayed in 2D.
    """
    image = Image(np.zeros((8, 4, 2)), scale=(1, 2, 4))
    vispy_image = VispyImageLayer(image, font_info=FontInfo())

    image._slice_dims(Dims(ndim=3, ndisplay=2, order=order))

    scene_size = vispy_image_scene_size(vispy_image)
    np.testing.assert_array_equal((8, 8, 0), scene_size)


@pytest.mark.parametrize('order', list(permutations((0, 1, 2))))
def test_3d_slice_of_3d_image_with_order(order):
    """See https://github.com/napari/napari/issues/4926

    We define a non-isotropic shape and scale that combined properly
    with any order should make a small cube when displayed in 3D.
    """
    image = Image(np.zeros((8, 4, 2)), scale=(1, 2, 4))
    vispy_image = VispyImageLayer(image, font_info=FontInfo())

    image._slice_dims(Dims(ndim=3, ndisplay=3, order=order))

    scene_size = vispy_image_scene_size(vispy_image)
    np.testing.assert_array_equal((8, 8, 8), scene_size)


@pytest.mark.parametrize('order', list(permutations((0, 1, 2, 3))))
def test_3d_slice_of_4d_image_with_order(order):
    """See https://github.com/napari/napari/issues/4926

    We define a non-isotropic shape and scale that combined properly
    with any order should make a small cube when displayed in 3D.
    """
    image = Image(np.zeros((16, 8, 4, 2)), scale=(1, 2, 4, 8))
    vispy_image = VispyImageLayer(image, font_info=FontInfo())

    image._slice_dims(Dims(ndim=4, ndisplay=3, order=order))

    scene_size = vispy_image_scene_size(vispy_image)
    np.testing.assert_array_equal((16, 16, 16), scene_size)


def test_no_float32_texture_support(monkeypatch):
    """Ensure Image node can be created if OpenGL driver lacks float textures.

    See #3988, #3990, #6652.
    """
    monkeypatch.setattr(
        'napari._vispy.layers.image.get_gl_extensions', lambda: ''
    )
    image = Image(np.zeros((16, 8, 4, 2), dtype='uint8'), scale=(1, 2, 4, 8))
    VispyImageLayer(image, font_info=FontInfo())


@pytest.fixture
def im_layer() -> Image:
    return Image(np.zeros((10, 10)))


@pytest.fixture
def pyramid_layer() -> Image:
    return Image([np.zeros((20, 20)), np.zeros((10, 10))])


def test_base_create(im_layer):
    VispyImageLayer(im_layer, font_info=FontInfo())


def set_translate(layer):
    layer.translate = (10, 10)


def set_affine_translate(layer):
    layer.affine.translate = (10, 10)
    layer.events.affine()


def set_rotate(layer):
    layer.rotate = 90


def set_affine_rotate(layer):
    layer.affine.rotate = 90
    layer.events.affine()


def no_op(layer):
    pass


@pytest.mark.parametrize(
    ('translate', 'exp_translate'),
    [
        (set_translate, (10, 10)),
        (set_affine_translate, (10, 10)),
        (no_op, (0, 0)),
    ],
    ids=('translate', 'affine_translate', 'no_op'),
)
@pytest.mark.parametrize(
    ('rotate', 'exp_rotate'),
    [
        (set_rotate, ((0, -1), (1, 0))),
        (set_affine_rotate, ((0, -1), (1, 0))),
        (no_op, ((1, 0), (0, 1))),
    ],
    ids=('rotate', 'affine_rotate', 'no_op'),
)
def test_transforming_child_node(
    im_layer, translate, exp_translate, rotate, exp_rotate
):
    viewer = ViewerModel()
    font_info = FontInfo()
    layer = VispyImageLayer(im_layer, font_info=font_info)

    overlay = create_vispy_overlay(
        BoundingBoxOverlay(),
        layer=im_layer,
        viewer=viewer,
        font_info=font_info,
        parent=layer.node,
    )
    layer._on_matrix_change()

    npt.assert_array_almost_equal(
        layer.node.transform.matrix[-1][:2], (-0.5, -0.5)
    )
    npt.assert_array_almost_equal(
        layer.node.transform.matrix[:2, :2], ((1, 0), (0, 1))
    )
    rotate(im_layer)
    translate(im_layer)
    npt.assert_array_almost_equal(
        overlay.node.transform.matrix[:2, :2], ((1, 0), (0, 1))
    )
    npt.assert_array_almost_equal(
        overlay.node.transform.matrix[-1][:2], (0.5, 0.5)
    )
    npt.assert_array_almost_equal(
        layer.node.transform.matrix[:2, :2], exp_rotate
    )
    if translate == set_translate and rotate == set_affine_rotate:
        npt.assert_array_almost_equal(
            layer.node.transform.matrix[-1][:2],
            np.dot(
                np.linalg.inv(exp_rotate),
                np.array([-0.5, -0.5]) + exp_translate,
            ),
        )
    else:
        npt.assert_array_almost_equal(
            layer.node.transform.matrix[-1][:2],
            np.dot(np.linalg.inv(exp_rotate), (-0.5, -0.5)) + exp_translate,
            # np.dot(np.linalg.inv(im_layer.affine.rotate), exp_translate)
        )


def test_transforming_child_node_pyramid(pyramid_layer):
    viewer = ViewerModel()
    font_info = FontInfo()
    layer = VispyImageLayer(pyramid_layer, font_info=font_info)

    overlay = create_vispy_overlay(
        BoundingBoxOverlay(),
        layer=pyramid_layer,
        viewer=viewer,
        font_info=font_info,
        parent=layer.node,
    )
    layer._on_matrix_change()

    corner_pixels_world = np.array([[0, 0], [20, 20]])
    npt.assert_array_almost_equal(
        layer.node.transform.matrix[-1][:2], (-0.5, -0.5)
    )
    npt.assert_array_almost_equal(
        overlay.node.transform.matrix[-1][:2], (0.5, 0.5)
    )
    pyramid_layer.translate = (-10, -10)
    pyramid_layer._update_draw(
        scale_factor=1,
        corner_pixels_displayed=corner_pixels_world,
        shape_threshold=(10, 10),
    )

    npt.assert_array_almost_equal(
        layer.node.transform.matrix[-1][:2], (-0.5, -0.5)
    )
    npt.assert_array_almost_equal(
        overlay.node.transform.matrix[-1][:2], (-9.5, -9.5)
    )


@pytest.mark.parametrize('scale', [1, 2])
@pytest.mark.parametrize('ndim', [3, 4])
@pytest.mark.parametrize('ndisplay', [2, 3])
def test_node_origin_is_consistent_with_multiscale(
    scale: int, ndim: int, ndisplay: int
):
    """See https://github.com/napari/napari/issues/6320"""
    scales = (scale,) * ndim
    font_info = FontInfo()

    # Define multi-scale image data with two levels where the
    # higher resolution is twice as high as the lower resolution.
    image = Image(
        data=[np.zeros((8,) * ndim), np.zeros((4,) * ndim)], scale=scales
    )
    vispy_image = VispyImageLayer(image, font_info=font_info)

    # Take a full slice at the highest resolution.
    image.corner_pixels = np.array([[0] * ndim, [8] * ndim])
    image._data_level = 0
    # Use a slice point of (1, 0, 0, ...) to have some non-zero slice coordinates.
    point = (1,) + (0,) * (ndim - 1)
    image._slice_dims(Dims(ndim=ndim, ndisplay=ndisplay, point=point))
    # Map the node's data origin to a vispy scene coordinate.
    high_res_origin = vispy_image.node.transform.map((0,) * ndisplay)

    # Take a full slice at the lowest resolution and map the origin again.
    image.corner_pixels = np.array([[0] * ndim, [4] * ndim])
    image._data_level = 1
    image._slice_dims(Dims(ndim=ndim, ndisplay=ndisplay, point=point))
    low_res_origin = vispy_image.node.transform.map((0,) * ndisplay)

    # The exact origin may depend on certain parameter values, but the
    # full high and low resolution slices should always map to the same
    # scene origin, since this defines the start of the visible extent.
    np.testing.assert_array_equal(high_res_origin, low_res_origin)


def test_3d_multiscale_half_voxel_uses_rendered_level():
    """The 3D half-voxel offset must use the rendered level, not the coarsest.

    A deep pyramid (e.g. 10 levels) has coarsest downsample_factors of
    512. If the offset always used the coarsest level, rendering level 0
    would apply a ~256-voxel ghost translation — far off-screen.
    """
    # 3-level 3D pyramid: level 0 = 64^3, level 1 = 32^3, level 2 = 16^3
    data = [
        np.zeros((64, 64, 64)),
        np.zeros((32, 32, 32)),
        np.zeros((16, 16, 16)),
    ]
    image = Image(data)
    vispy_image = VispyImageLayer(image, font_info=FontInfo())

    image._slice_dims(Dims(ndim=3, ndisplay=3))

    # Render the finest level (downsample factor 1)
    image.locked_data_level = 0
    translate_fine = vispy_image.node.transform.matrix[-1, :3].copy()

    # Render the coarsest level (downsample factor 4)
    image.locked_data_level = 2
    translate_coarse = vispy_image.node.transform.matrix[-1, :3].copy()

    # Level 0 has downsample factor 1 → half-voxel offset = 0.
    # The old bug applied the coarsest offset (4-1)/2 = 1.5 to every
    # level, so translate_fine would have been [1.5, 1.5, 1.5] too.
    npt.assert_array_almost_equal(translate_fine, [0, 0, 0])

    # Level 2 has downsample factor 4 → half-voxel offset = (4-1)/2 = 1.5
    npt.assert_array_almost_equal(translate_coarse, [1.5, 1.5, 1.5])


def test_3d_multiscale_response_keeps_its_transform():
    image = Image(
        [np.zeros((16, 24, 32)), np.ones((8, 8, 8))], locked_data_level=1
    )
    visual = VispyImageLayer(image, font_info=FontInfo())
    image._slice_dims(Dims(ndim=3, ndisplay=3))
    coarse = image._slice
    coarse_matrix = visual.node.transform.matrix.copy()
    npt.assert_allclose(coarse_matrix[-1, :3], (1.5, 1, 0.5))

    image.locked_data_level = 0
    npt.assert_allclose(visual.node.transform.matrix[-1, :3], 0)

    # A completed read can be presented after a newer level was requested.
    image._slicing_state._update_slice_response(coarse)
    image.events.set_data()
    assert image.data_level == 0
    npt.assert_array_equal(visual.node.transform.matrix, coarse_matrix)


def test_2d_multiscale_response_keeps_its_overlay_position(pyramid_layer):
    image = pyramid_layer
    font_info = FontInfo()
    visual = VispyImageLayer(image, font_info=font_info)
    overlay = create_vispy_overlay(
        BoundingBoxOverlay(),
        layer=image,
        viewer=ViewerModel(),
        font_info=font_info,
        parent=visual.node,
    )
    image.corner_pixels = np.array([[3, 5], [6, 9]])
    request = image._slicing_state._make_slice_request(Dims(ndim=2))

    # Simulate the camera moving after the request was made.
    image.corner_pixels[0] = (5, 6)
    response = request()
    image._slicing_state._update_slice_response(response)
    image.events.set_data()

    assert response.image.raw.shape == (4, 5)
    npt.assert_allclose(visual.node.transform.matrix[-1, :2], (9.5, 5.5))
    npt.assert_allclose(overlay.node.transform.matrix[-1, :2], (-4.5, -2.5))


def test_world_units_impact_scale():
    nm = get_application_registry().nm
    font_info = FontInfo()
    image = Image(np.zeros((10, 10)), units=('um', 'um'))
    vispy_image = VispyImageLayer(image, font_info=font_info)

    assert vispy_image._world_to_layer_units_scale == (1, 1)

    vispy_image.world_units = (nm, nm)
    npt.assert_array_almost_equal(
        vispy_image._world_to_layer_units_scale, (1000, 1000)
    )

    vispy_image.world_units = None
    assert vispy_image._world_to_layer_units_scale == (1, 1)


def test_changing_data_dimensionality_updates_units_scale():
    """Regression test for https://github.com/napari/napari/issues/9164

    When a layer's data changes dimensionality (e.g., 2D -> 3D), the
    cached _world_to_layer_units_scale must be updated to match the
    new ndim before _on_matrix_change tries to index it.
    """
    font_info = FontInfo()

    # Start with 2D data
    image = Image(np.zeros((10, 10)))
    vispy_image = VispyImageLayer(image, font_info=font_info)
    assert vispy_image._world_to_layer_units_scale == (1, 1)

    # Changing data to 3D should not cause an IndexError in
    # _on_matrix_change (called via _on_data_change).
    image.data = np.zeros((5, 10, 10))
    assert len(vispy_image._world_to_layer_units_scale) == image.ndim
    # _on_matrix_change should succeed without IndexError

    # Changing back to 2D should also work
    image.data = np.zeros((10, 10))
    assert len(vispy_image._world_to_layer_units_scale) == image.ndim
