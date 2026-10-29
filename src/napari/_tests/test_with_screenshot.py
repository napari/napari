import numpy as np
import pytest

from napari._tests.utils import skip_local_popups, skip_on_win_ci
from napari.layers import Shapes
from napari.utils._test_utils import read_only_mouse_event
from napari.utils.interactions import (
    mouse_move_callbacks,
    mouse_press_callbacks,
    mouse_release_callbacks,
)


@skip_on_win_ci
@skip_local_popups
def test_z_order_adding_removing_images(make_napari_viewer):
    """Test z order is correct after adding/ removing images."""
    data = np.ones((11, 11))

    viewer = make_napari_viewer(show=True)
    viewer.add_image(data, colormap='red', name='red')
    viewer.add_image(data, colormap='green', name='green')
    viewer.add_image(data, colormap='blue', name='blue')

    # Check that blue is visible
    screenshot = viewer.screenshot(canvas_only=True, flash=False)
    center = tuple(np.round(np.divide(screenshot.shape[:2], 2)).astype(int))
    np.testing.assert_almost_equal(screenshot[center], [0, 0, 255, 255])

    # Remove and re-add image
    viewer.layers.remove('red')
    viewer.add_image(data, colormap='red', name='red')
    # Check that red is visible
    screenshot = viewer.screenshot(canvas_only=True, flash=False)
    np.testing.assert_almost_equal(screenshot[center], [255, 0, 0, 255])

    # Remove two other images
    viewer.layers.remove('green')
    viewer.layers.remove('blue')
    # Check that red is still visible
    screenshot = viewer.screenshot(canvas_only=True, flash=False)
    np.testing.assert_almost_equal(screenshot[center], [255, 0, 0, 255])

    # Add two other layers back
    viewer.add_image(data, colormap='green', name='green')
    viewer.add_image(data, colormap='blue', name='blue')
    # Check that blue is visible
    screenshot = viewer.screenshot(canvas_only=True, flash=False)
    np.testing.assert_almost_equal(screenshot[center], [0, 0, 255, 255])

    # Hide blue
    viewer.layers['blue'].visible = False
    # Check that green is visible. Note this assert was failing before #1463
    screenshot = viewer.screenshot(canvas_only=True, flash=False)
    np.testing.assert_almost_equal(screenshot[center], [0, 255, 0, 255])


@skip_on_win_ci
@skip_local_popups
def test_z_order_images(make_napari_viewer):
    """Test changing order of images changes z order in display."""
    data = np.ones((11, 11))

    viewer = make_napari_viewer(show=True)
    viewer.add_image(data, colormap='red')
    viewer.add_image(data, colormap='blue')
    screenshot = viewer.screenshot(canvas_only=True, flash=False)
    center = tuple(np.round(np.divide(screenshot.shape[:2], 2)).astype(int))
    # Check that blue is visible
    np.testing.assert_almost_equal(screenshot[center], [0, 0, 255, 255])

    viewer.layers.move(1, 0)
    screenshot = viewer.screenshot(canvas_only=True, flash=False)
    center = tuple(np.round(np.divide(screenshot.shape[:2], 2)).astype(int))
    # Check that red is now visible
    np.testing.assert_almost_equal(screenshot[center], [255, 0, 0, 255])


@skip_on_win_ci
@skip_local_popups
def test_z_order_image_points(make_napari_viewer):
    """Test changing order of image and points changes z order in display."""
    data = np.ones((11, 11))

    viewer = make_napari_viewer(show=True)
    viewer.add_image(data, colormap='red')
    viewer.add_points([5, 5], face_color='blue', size=10)
    screenshot = viewer.screenshot(canvas_only=True, flash=False)
    center = tuple(np.round(np.divide(screenshot.shape[:2], 2)).astype(int))
    # Check that blue is visible
    np.testing.assert_almost_equal(screenshot[center], [0, 0, 255, 255])

    viewer.layers.move(1, 0)
    screenshot = viewer.screenshot(canvas_only=True, flash=False)
    center = tuple(np.round(np.divide(screenshot.shape[:2], 2)).astype(int))
    # Check that red is now visible
    np.testing.assert_almost_equal(screenshot[center], [255, 0, 0, 255])


@skip_on_win_ci
@skip_local_popups
def test_z_order_images_after_ndisplay(make_napari_viewer):
    """Test z order of images remanins constant after chaning ndisplay."""
    data = np.ones((11, 11))

    viewer = make_napari_viewer(show=True)
    viewer.add_image(data, colormap='red')
    viewer.add_image(data, colormap='blue')
    screenshot = viewer.screenshot(canvas_only=True, flash=False)
    center = tuple(np.round(np.divide(screenshot.shape[:2], 2)).astype(int))
    # Check that blue is visible
    np.testing.assert_almost_equal(screenshot[center], [0, 0, 255, 255])

    # Switch to 3D rendering
    viewer.dims.ndisplay = 3
    screenshot = viewer.screenshot(canvas_only=True, flash=False)
    center = tuple(np.round(np.divide(screenshot.shape[:2], 2)).astype(int))
    # Check that blue is still visible
    np.testing.assert_almost_equal(screenshot[center], [0, 0, 255, 255])

    # Switch back to 2D rendering
    viewer.dims.ndisplay = 2
    screenshot = viewer.screenshot(canvas_only=True, flash=False)
    center = tuple(np.round(np.divide(screenshot.shape[:2], 2)).astype(int))
    # Check that blue is still visible
    np.testing.assert_almost_equal(screenshot[center], [0, 0, 255, 255])


@pytest.mark.skip('Image is 1 pixel thick in 3D, so point is swallowed')
@skip_on_win_ci
@skip_local_popups
def test_z_order_image_points_after_ndisplay(make_napari_viewer):
    """Test z order of image and points remanins constant after chaning ndisplay."""
    data = np.ones((11, 11))

    viewer = make_napari_viewer(show=True)
    viewer.add_image(data, colormap='red')
    viewer.add_points([5, 5], face_color='blue', size=5)
    screenshot = viewer.screenshot(canvas_only=True, flash=False)
    center = tuple(np.round(np.divide(screenshot.shape[:2], 2)).astype(int))
    # Check that blue is visible
    np.testing.assert_almost_equal(screenshot[center], [0, 0, 255, 255])

    # Switch to 3D rendering
    viewer.dims.ndisplay = 3
    screenshot = viewer.screenshot(canvas_only=True, flash=False)
    center = tuple(np.round(np.divide(screenshot.shape[:2], 2)).astype(int))
    # Check that blue is still visible
    np.testing.assert_almost_equal(screenshot[center], [0, 0, 255, 255])

    # Switch back to 2D rendering
    viewer.dims.ndisplay = 2
    screenshot = viewer.screenshot(canvas_only=True, flash=False)
    center = tuple(np.round(np.divide(screenshot.shape[:2], 2)).astype(int))
    # Check that blue is still visible
    np.testing.assert_almost_equal(screenshot[center], [0, 0, 255, 255])


@skip_on_win_ci
@skip_local_popups
def test_changing_image_colormap(make_napari_viewer):
    """Test changing colormap changes rendering."""
    viewer = make_napari_viewer(show=True)

    data = np.ones((20, 20, 20))
    layer = viewer.add_image(data, contrast_limits=[0, 1])

    screenshot = viewer.screenshot(canvas_only=True, flash=False)
    center = tuple(np.round(np.divide(screenshot.shape[:2], 2)).astype(int))
    np.testing.assert_almost_equal(screenshot[center], [255, 255, 255, 255])

    layer.colormap = 'red'
    screenshot = viewer.screenshot(canvas_only=True, flash=False)
    np.testing.assert_almost_equal(screenshot[center], [255, 0, 0, 255])

    viewer.dims.ndisplay = 3
    screenshot = viewer.screenshot(canvas_only=True, flash=False)
    np.testing.assert_almost_equal(screenshot[center], [255, 0, 0, 255])

    layer.colormap = 'blue'
    screenshot = viewer.screenshot(canvas_only=True, flash=False)
    np.testing.assert_almost_equal(screenshot[center], [0, 0, 255, 255])

    viewer.dims.ndisplay = 2
    screenshot = viewer.screenshot(canvas_only=True, flash=False)
    np.testing.assert_almost_equal(screenshot[center], [0, 0, 255, 255])


@skip_on_win_ci
@skip_local_popups
def test_changing_image_gamma(make_napari_viewer):
    """Test changing gamma changes rendering."""
    viewer = make_napari_viewer(show=True)

    data = np.ones((20, 20, 20))
    layer = viewer.add_image(data, contrast_limits=[0, 2])

    screenshot = viewer.screenshot(canvas_only=True, flash=False)
    center = tuple(np.round(np.divide(screenshot.shape[:2], 2)).astype(int))
    assert 127 <= screenshot[(*center, 0)] <= 129

    layer.gamma = 0.1
    screenshot = viewer.screenshot(canvas_only=True, flash=False)
    assert screenshot[(*center, 0)] > 230

    viewer.dims.ndisplay = 3
    screenshot = viewer.screenshot(canvas_only=True, flash=False)
    assert screenshot[(*center, 0)] > 230

    layer.gamma = 1.9
    screenshot = viewer.screenshot(canvas_only=True, flash=False)
    assert screenshot[(*center, 0)] < 80

    viewer.dims.ndisplay = 2
    screenshot = viewer.screenshot(canvas_only=True, flash=False)
    assert screenshot[(*center, 0)] < 80


@skip_on_win_ci
@skip_local_popups
def test_grid_mode(make_napari_viewer):
    # CMYBGR is the default color order when adding multichannel images.
    # See `napari.layers.utils.stack_utils.split_channels`.
    color = [
        [0, 255, 255, 255],
        [255, 0, 255, 255],
        [255, 255, 0, 255],
        [0, 0, 255, 255],
        [0, 255, 0, 255],
        [255, 0, 0, 255],
    ]

    viewer = make_napari_viewer(show=True)

    # Add 6 image layers
    data = np.ones((6, 15, 15))
    viewer.add_image(data, channel_axis=0, blending='translucent')

    assert not viewer.canvas.grid.enabled
    assert viewer.canvas.grid.actual_shape(viewer.layers) == (1, 1)
    assert viewer.canvas.grid.stride == 1

    # check screenshot
    screenshot = viewer.screenshot(canvas_only=True, flash=False)
    center = tuple(np.round(np.divide(screenshot.shape[:2], 2)).astype(int))
    np.testing.assert_almost_equal(screenshot[center], color[-1])

    # enter grid view
    viewer.canvas.grid.enabled = True
    assert viewer.canvas.grid.enabled
    assert viewer.canvas.grid.actual_shape(viewer.layers) == (2, 3)
    assert viewer.canvas.grid.stride == 1

    # check screenshot
    screenshot = viewer.screenshot(canvas_only=True, flash=False)
    # sample 6 squares of the grid and check they have right colors
    pos = [
        (1 / 4, 1 / 6),
        (1 / 4, 3 / 6),
        (1 / 4, 5 / 6),
        (3 / 4, 1 / 6),
        (3 / 4, 3 / 6),
        (3 / 4, 5 / 6),
    ]
    for c, p in zip(color, pos, strict=False):
        coord = tuple(
            np.round(np.multiply(screenshot.shape[:2], p)).astype(int)
        )
        np.testing.assert_almost_equal(screenshot[coord], c)

    # reorder layers, swapping 0 and 5
    viewer.layers.move(5, 0)
    viewer.layers.move(1, 6)
    # swapping the expected colors
    color = np.array(color)[[5, 1, 2, 3, 4, 0]]

    # check screenshot
    screenshot = viewer.screenshot(canvas_only=True, flash=False)
    for c, p in zip(color, pos, strict=False):
        coord = tuple(
            np.round(np.multiply(screenshot.shape[:2], p)).astype(int)
        )
        np.testing.assert_almost_equal(screenshot[coord], c)

    # return to stack view
    viewer.canvas.grid.enabled = False
    assert not viewer.canvas.grid.enabled
    assert viewer.canvas.grid.actual_shape(viewer.layers) == (1, 1)
    assert viewer.canvas.grid.stride == 1


@skip_on_win_ci
@skip_local_popups
def test_changing_image_attenuation(make_napari_viewer):
    """Test changing attenuation value changes rendering."""
    data = np.zeros((100, 10, 10))
    data[0] = 1

    viewer = make_napari_viewer(show=True)
    viewer.dims.ndisplay = 3
    viewer.add_image(data, contrast_limits=[0, 1])

    # normal mip
    viewer.layers[0].rendering = 'mip'
    screenshot = viewer.screenshot(canvas_only=True, flash=False)
    center = tuple(np.round(np.divide(screenshot.shape[:2], 2)).astype(int))
    mip_value = screenshot[center][0]

    # Note that zero attenuation still looks attenuated because of sampling: MIP refines
    # its search for the max, AMIP does not, so we see some 'attenuation' at
    # 'zero attenuation' because of the sampling artifact
    viewer.layers[0].rendering = 'attenuated_mip'
    viewer.layers[0].attenuation = 0.0
    screenshot = viewer.screenshot(canvas_only=True, flash=False)
    zero_att_value = screenshot[center][0]

    # increase attenuation
    viewer.layers[0].attenuation = 0.5
    screenshot = viewer.screenshot(canvas_only=True, flash=False)
    more_att_value = screenshot[center][0]

    # Check that attenuated values are below mip values, note that the future test will be that
    # more attenuation will result in a dimmer value than zero attenuation, but that is not true
    # previously because of a quirk in the attenuation formula
    assert more_att_value < mip_value
    assert zero_att_value <= mip_value
    # TODO: comment back in when future implementation is in place
    # assert more_att_value < zero_att_value


@skip_on_win_ci
@skip_local_popups
def test_image_attenuation_with_depth(make_napari_viewer):
    """Test a bright slab gets dimmer the more dim voxels are in front of it."""
    viewer = make_napari_viewer(show=True)
    viewer.dims.ndisplay = 3

    values = []

    # loop creating 3 visualizations of a bright slab with dim voxels in front and
    # in back of it, the more dim voxels in front, the more the bright slab is
    # attenuated, so the peak value of the amip should be lower
    for dim_depth in (5, 10, 15):
        # bright slab 3 voxels thick, dim voxels on both sides of it
        data = np.full((2 * dim_depth + 3, 10, 10), 50.0)
        data[dim_depth : dim_depth + 3] = 255
        viewer.layers.clear()
        viewer.add_image(
            data,
            contrast_limits=[0, 255],
            rendering='attenuated_mip',
            attenuation=0.1,
        )
        screenshot = viewer.screenshot(canvas_only=True, flash=False)
        height, width = screenshot.shape[:2]
        values.append(screenshot[height // 2, width // 2, 0])

    assert values[0] > values[1] > values[2]


@skip_on_win_ci
@skip_local_popups
def test_labels_painting(make_napari_viewer):
    """Test painting labels updates image."""
    data = np.zeros((100, 100), dtype=np.int32)

    viewer = make_napari_viewer(show=True)
    viewer.add_labels(data)
    layer = viewer.layers[0]

    screenshot = viewer.screenshot(canvas_only=True, flash=False)

    # Check that no painting has occurred
    assert layer.data.max() == 0
    assert screenshot[:, :, :2].max() == 0

    # Enter paint mode
    viewer.cursor.position = (0, 0)
    layer.mode = 'paint'
    layer.selected_label = 3

    # Simulate click
    event = read_only_mouse_event(
        type='mouse_press',
        is_dragging=False,
        position=viewer.cursor.position,
    )
    mouse_press_callbacks(layer, event)

    viewer.cursor.position = (100, 100)

    # Simulate drag
    event = read_only_mouse_event(
        type='mouse_move',
        is_dragging=True,
        position=viewer.cursor.position,
    )
    mouse_move_callbacks(layer, event)

    # Simulate release
    event = read_only_mouse_event(
        type='mouse_release',
        is_dragging=False,
        position=viewer.cursor.position,
    )

    mouse_release_callbacks(layer, event)

    event = read_only_mouse_event(
        type='mouse_press',
        is_dragging=False,
        position=viewer.cursor.position,
    )
    mouse_press_callbacks(layer, event)

    screenshot = viewer.screenshot(canvas_only=True, flash=False)
    # Check that painting has now occurred
    assert layer.data.max() > 0
    assert screenshot[:, :, :2].max() > 0


@skip_on_win_ci
@skip_local_popups
def test_welcome(make_napari_viewer):
    """Test that the welcome widget is visible in canvas screenshots."""
    viewer = make_napari_viewer(show=True, show_welcome_screen=True)

    # Check something is visible
    screenshot = viewer.screenshot(canvas_only=True, flash=False)
    assert len(viewer.layers) == 0
    assert screenshot[..., :-1].max() > 0

    # Check adding zeros image makes it go away
    viewer.add_image(np.zeros((1, 1)))
    screenshot = viewer.screenshot(canvas_only=True, flash=False)
    assert len(viewer.layers) == 1
    assert screenshot[..., :-1].max() == 0

    # Remove layer and check something is visible again
    viewer.layers.pop(0)
    screenshot = viewer.screenshot(canvas_only=True, flash=False)
    assert len(viewer.layers) == 0
    assert screenshot[..., :-1].max() > 0


@skip_on_win_ci
@skip_local_popups
def test_welcome_overlay_covers_other_overlays(make_napari_viewer):
    """Test that the welcome widget covers scale bar and axes when no layers."""
    viewer = make_napari_viewer(show=True, show_welcome_screen=True)
    launch_screenshot = viewer.screenshot(canvas_only=True, flash=False)

    viewer.scale_bar.visible = True
    viewer.scene.overlays.axes.visible = True

    screenshot_with_overlays = viewer.screenshot(canvas_only=True, flash=False)

    np.testing.assert_array_equal(launch_screenshot, screenshot_with_overlays)


@skip_on_win_ci
@skip_local_popups
def test_axes_visible(make_napari_viewer):
    """Test that something appears when axes become visible."""
    viewer = make_napari_viewer(show=True)

    # Check axes are not visible
    launch_screenshot = viewer.screenshot(canvas_only=True, flash=False)
    assert not viewer.scene.overlays.axes.visible

    # Make axes visible and check something is seen
    viewer.scene.overlays.axes.visible = True
    on_screenshot = viewer.screenshot(canvas_only=True, flash=False)
    assert viewer.scene.overlays.axes.visible
    assert abs(on_screenshot - launch_screenshot).max() > 0

    # Make axes not visible and check they are gone
    viewer.scene.overlays.axes.visible = False
    off_screenshot = viewer.screenshot(canvas_only=True, flash=False)
    assert not viewer.scene.overlays.axes.visible
    np.testing.assert_almost_equal(launch_screenshot, off_screenshot)


@skip_on_win_ci
@skip_local_popups
def test_crosshair_drawn_at_cursor(make_napari_viewer):
    """Test the crosshair is drawn around the cursor position."""
    viewer = make_napari_viewer(show=True)
    viewer.add_image(np.zeros((100, 100)))
    viewer.cursor.position = (50.0, 50.0)

    crosshair = viewer.scene.overlays.crosshair
    crosshair.visible = True
    crosshair.gap = 40
    crosshair.color = 'red'
    crosshair.opacity = 1

    def red_pixels():
        """Mask of the red crosshair pixels in the canvas."""
        screenshot = viewer.screenshot(canvas_only=True, flash=False)
        # the lines are antialiased: when one falls between two pixel rows,
        # each row only gets about half of the color. The background is
        # black, so a low threshold is enough to tell them apart.
        return (
            (screenshot[..., 0] > 50)
            & (screenshot[..., 1] < 50)
            & (screenshot[..., 2] < 50)
        )

    red = red_pixels()

    # the crosshair is made of a horizontal and a vertical line. Check both
    # are found, as otherwise argmax picks the first row/column with any red
    assert red.sum(axis=1).max() > crosshair.gap
    assert red.sum(axis=0).max() > crosshair.gap
    row = int(np.argmax(red.sum(axis=1)))
    col = int(np.argmax(red.sum(axis=0)))

    # the centre of the crosshair is empty, the gap is as wide as requested
    assert not red[row, col]
    assert red[row, col - crosshair.gap]
    assert red[row, col + crosshair.gap]

    # moving the cursor moves the crosshair
    viewer.cursor.position = (25.0, 75.0)
    moved = red_pixels()
    assert int(np.argmax(moved.sum(axis=0))) != col

    # wider lines cover more rows at the left edge (horizontal line only)
    thin = moved[:, :5].any(axis=1).sum()
    crosshair.width = 20
    wide = red_pixels()
    # the horizontal line is as thick (at least 20 screen pixels, more
    # on a scaled display) next to the gap as at both canvas edges. A
    # twisted quad used to make it about half as thick near the centre.
    centre_col = int(np.argmax(wide.sum(axis=0)))
    thickness = [
        wide[:, c].sum() for c in (2, centre_col - crosshair.gap - 5, -3)
    ]
    assert min(thickness) >= 20
    assert max(thickness) - min(thickness) <= 1
    assert thickness[0] >= thin + 15


@skip_on_win_ci
@skip_local_popups
def test_scale_bar_visible(make_napari_viewer):
    """Test that something appears when scale bar becomes visible."""
    viewer = make_napari_viewer(show=True)

    # Check scale bar is not visible
    launch_screenshot = viewer.screenshot(canvas_only=True, flash=False)
    assert not viewer.canvas.overlays.scale_bar.visible

    # Make scale bar visible and check something is seen
    viewer.canvas.overlays.scale_bar.visible = True
    on_screenshot = viewer.screenshot(canvas_only=True, flash=False)
    assert viewer.canvas.overlays.scale_bar.visible
    assert abs(on_screenshot - launch_screenshot).max() > 0

    # Make scale bar not visible and check it is gone
    viewer.canvas.overlays.scale_bar.visible = False
    off_screenshot = viewer.screenshot(canvas_only=True, flash=False)
    assert not viewer.canvas.overlays.scale_bar.visible
    np.testing.assert_almost_equal(launch_screenshot, off_screenshot)


@skip_on_win_ci
@skip_local_popups
def test_screenshot_has_no_border(make_napari_viewer):
    """See https://github.com/napari/napari/issues/3357"""
    viewer = make_napari_viewer(show=True)
    image_data = np.ones((60, 80), dtype=np.float32)
    viewer.add_image(image_data, colormap='red')
    # Zoom in dramatically to make the screenshot all red.
    viewer.scene.camera.zoom = 1000

    screenshot = viewer.screenshot(canvas_only=True, flash=False)

    expected = np.broadcast_to([255, 0, 0, 255], screenshot.shape)
    np.testing.assert_array_equal(screenshot, expected)


@skip_on_win_ci
@skip_local_popups
def test_screenshot_scale_keeps_view(make_napari_viewer):
    """Scaling a screenshot should keep the same field of view."""
    viewer = make_napari_viewer(show=True)

    # four quadrants with a distinct colour each, so we can tell which part of
    # the image is visible regardless of the scale factor
    data = np.zeros((60, 80, 4), dtype=np.uint8)
    data[:30, :40] = [255, 0, 0, 255]  # top-left, red
    data[:30, 40:] = [0, 255, 0, 255]  # top-right, green
    data[30:, :40] = [0, 0, 255, 255]  # bottom-left, blue
    data[30:, 40:] = [255, 255, 0, 255]  # bottom-right, yellow
    viewer.add_image(data, rgb=True)

    # make the image fill the canvas exactly
    viewer.window._qt_viewer.canvas.size = data.shape[:2]
    viewer.scene.camera.zoom = 1

    device_px_ratio = viewer.window._qt_viewer.canvas._scene_canvas.pixel_scale

    screenshot = viewer.screenshot(canvas_only=True, flash=False)
    assert screenshot.shape == (
        data.shape[0] * device_px_ratio,
        data.shape[1] * device_px_ratio,
        4,
    )

    # scaling the screenshot should keep the same field of view, but at double
    # the resolution
    scale_factor = 2
    scaled = viewer.screenshot(
        canvas_only=True, flash=False, scale=scale_factor
    )
    assert scaled.shape == (
        data.shape[0] * device_px_ratio * scale_factor,
        data.shape[1] * device_px_ratio * scale_factor,
        4,
    )

    # the same four quadrants should be visible at the same relative positions
    # in both screenshots
    for relative_position, expected in [
        ((0.2, 0.2), [255, 0, 0, 255]),
        ((0.2, 0.8), [0, 255, 0, 255]),
        ((0.8, 0.2), [0, 0, 255, 255]),
        ((0.8, 0.8), [255, 255, 0, 255]),
    ]:
        for image in (screenshot, scaled):
            position = tuple(
                (np.array(image.shape[:2]) * relative_position).astype(int)
            )
            np.testing.assert_array_equal(image[position], expected)


@skip_on_win_ci
@skip_local_popups
def test_blending_modes_with_canvas(make_napari_viewer):
    shape = (60, 80)
    viewer = make_napari_viewer(show=True)

    # add two images with different values
    img1 = np.full(shape, 20, np.uint8)
    img2 = np.full(shape, 50, np.uint8)
    img1_layer = viewer.add_image(img1)
    img2_layer = viewer.add_image(img2)

    viewer.window._qt_viewer.canvas.size = shape
    viewer.scene.camera.zoom = 1

    # check that additive behaves correctly with black canvas
    img1_layer.blending = 'additive'
    img2_layer.blending = 'additive'
    screenshot = viewer.screenshot(canvas_only=True, flash=False)
    np.testing.assert_array_equal(screenshot[:, :, 0], img1 + img2)

    # minimum should not result in black background if canvas is black
    img1_layer.blending = 'minimum'
    img2_layer.blending = 'minimum'
    screenshot = viewer.screenshot(canvas_only=True, flash=False)
    np.testing.assert_array_equal(screenshot[:, :, 0], np.minimum(img1, img2))
    # toggle visibility of bottom layer
    img1_layer.visible = False
    screenshot = viewer.screenshot(canvas_only=True, flash=False)
    np.testing.assert_array_equal(screenshot[:, :, 0], img2)
    # and canvas should not affect the above results
    viewer.window._qt_viewer.canvas.bgcolor = 'white'

    # check that additive behaves correctly, despite white canvas
    img1_layer.visible = True
    img1_layer.blending = 'additive'
    img2_layer.blending = 'additive'
    screenshot = viewer.screenshot(canvas_only=True, flash=False)
    np.testing.assert_array_equal(screenshot[:, :, 0], img1 + img2)
    # toggle visibility of bottom layer
    img1_layer.visible = False
    screenshot = viewer.screenshot(canvas_only=True, flash=False)
    np.testing.assert_array_equal(screenshot[:, :, 0], img2)
    # minimum should always work with white canvas bgcolor
    img1_layer.visible = True
    img1_layer.blending = 'minimum'
    img2_layer.blending = 'minimum'
    screenshot = viewer.screenshot(canvas_only=True, flash=False)
    np.testing.assert_array_equal(screenshot[:, :, 0], np.minimum(img1, img2))


@skip_on_win_ci
@skip_local_popups
def test_shapes_with_holes(make_napari_viewer):
    """Check that a shape with a hole in it is indeed rendered with a hole.

    See https://github.com/napari/napari/issues/5673.
    """
    embedded = np.array(
        [
            [0, 0],  # outer triangle 0
            [0, 100],  # outer triangle 1 (clockwise)
            [100, 50],  # outer triangle 2
            [50, 30],  # go to inner triangle 0
            [50, 70],  # inner triangle 1
            [20, 50],  # inner triangle 2  (counterclockwise)
            [50, 30],  # back to inner triangle 0
            [100, 50],
        ]  # back to outer triangle 2
    )  # final edge to outer triangle 0 implicit

    # show must be True or the screenshot will be blank
    viewer = make_napari_viewer(show=True)
    viewer.add_shapes(embedded, shape_type='polygon', edge_width=0)
    screenshot = viewer.screenshot(canvas_only=True, flash=False)
    # center should have a hole
    # use -1 because edge is exactly halfway down.
    center = (screenshot.shape[0] // 2 - 1, screenshot.shape[1] // 2)
    # ignore alpha channel
    np.testing.assert_array_equal(screenshot[center][:3], 0)


@skip_local_popups
def test_active_layer_highlight_visibility(qt_viewer):
    qt_viewer.show()
    viewer = qt_viewer.viewer

    # add shapes layer setting edge and face color to `black` (so shapes aren't
    # visible unless they're selected), create a rectangle and select the created shape
    shapes_layer: Shapes = viewer.add_shapes(
        edge_color='black', face_color='black'
    )
    shapes_layer.add_rectangles([[0, 0], [1, 1]])
    shapes_layer.selected_data = {0}

    # there should be a highlight so a screenshot should have something visible
    highlight_screenshot = qt_viewer.screenshot(flash=False)
    # check screenshot ignoring alpha
    assert highlight_screenshot[..., :-1].max() > 0

    # clear viewer layer selection
    viewer.layers.selection.clear()

    # there shouldn't be a highlight so a new screenshot shouldn't have something visible
    no_highlight_screenshot = qt_viewer.screenshot(flash=False)
    # check screenshot ignoring alpha
    assert no_highlight_screenshot[..., :-1].max() == 0

    # select again the layer with the rectangle shape
    viewer.layers.selection.add(shapes_layer)

    # there should be a highlight so a screenshot should have something visible
    reselection_highlight_screenshot = qt_viewer.screenshot(flash=False)
    # check screenshot ignoring alpha
    assert reselection_highlight_screenshot[..., :-1].max() > 0
