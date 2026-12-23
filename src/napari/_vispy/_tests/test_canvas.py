from unittest.mock import MagicMock

import numpy as np

from napari.components.overlays import (
    BoundingBoxOverlay,
    CanvasOverlay,
    ScaleBarOverlay,
    SceneAxesOverlay,
)
from napari.settings import get_settings
from napari.utils.theme import _themes


def test_scene_overlays(qt_viewer):
    viewer = qt_viewer.viewer
    vispy_canvas = qt_viewer.canvas

    for overlay in viewer.scene.overlays.values():
        # vispy overlays only exist if they are visible at least once
        overlay.visible = True
        assert (
            vispy_canvas._viewer_overlay_to_visual[overlay][0].node
            in vispy_canvas.view.scene.children
        )

    old_vispy_scene_overlays = dict(
        vispy_canvas._viewer_overlay_to_visual.items()
    )

    new_overlay = SceneAxesOverlay(visible=True)
    viewer.scene.overlays.test = new_overlay

    assert new_overlay in vispy_canvas._viewer_overlay_to_visual
    new_overlay_node = vispy_canvas._viewer_overlay_to_visual[new_overlay][
        0
    ].node
    assert new_overlay_node in vispy_canvas.view.scene.children
    assert new_overlay_node not in vispy_canvas.view.children

    # old visuals should still be there, as they are reused when possible
    for _, vispy_overlays in old_vispy_scene_overlays.items():
        for vispy_overlay in vispy_overlays:
            assert vispy_overlay.node in vispy_canvas.view.scene.children

    viewer.scene.overlays.pop('test')
    assert new_overlay not in vispy_canvas._viewer_overlay_to_visual
    assert new_overlay_node not in vispy_canvas.view.children


def test_canvas_overlays(qt_viewer):
    canvas = qt_viewer.viewer.canvas
    vispy_canvas = qt_viewer.canvas

    for overlay in canvas.overlays.values():
        # vispy overlays only exist if they are visible at least once
        overlay.visible = True
        assert all(
            visual.node in vispy_canvas.view.children
            for visual in vispy_canvas._viewer_overlay_to_visual[overlay]
        )

    old_vispy_canvas_overlays = {
        k: list(v) for k, v in vispy_canvas._viewer_overlay_to_visual.items()
    }

    new_overlay = ScaleBarOverlay(visible=True)
    canvas.overlays.test = new_overlay

    assert new_overlay in vispy_canvas._viewer_overlay_to_visual
    new_overlay_node = vispy_canvas._viewer_overlay_to_visual[new_overlay][
        0
    ].node
    assert new_overlay_node not in vispy_canvas.view.scene.children
    assert new_overlay_node in vispy_canvas.view.children

    # old visuals should still be there, as they are reused when possible
    for _, vispy_overlays in old_vispy_canvas_overlays.items():
        for vispy_overlay in vispy_overlays:
            assert vispy_overlay.node in vispy_canvas.view.children

    canvas.overlays.pop('test')
    assert new_overlay not in vispy_canvas._viewer_overlay_to_visual
    assert new_overlay_node not in vispy_canvas.view.children


def test_layer_overlays(qt_viewer):
    viewer = qt_viewer.viewer
    canvas = qt_viewer.canvas

    view_children = len(canvas.view.children)
    scene_children = len(canvas.view.scene.children)

    assert not canvas._layer_overlay_to_visual

    layer = viewer.add_points()
    layer_node = canvas.layer_to_visual[layer].node

    for overlay in layer._overlays.values():
        # vispy overlays only exist if they are visible at least once
        overlay.visible = True
        if isinstance(overlay, CanvasOverlay):
            assert (
                canvas._layer_overlay_to_visual[layer][overlay].node
                in canvas.view.children
            )
        else:
            assert (
                canvas._layer_overlay_to_visual[layer][overlay].node
                in layer_node.children
            )

    old_vispy_overlays = {**canvas._layer_overlay_to_visual[layer]}

    new_overlay = BoundingBoxOverlay(visible=True)
    layer._overlays['test'] = new_overlay

    assert new_overlay in canvas._layer_overlay_to_visual[layer]
    new_overlay_node = canvas._layer_overlay_to_visual[layer][new_overlay].node
    assert new_overlay_node in layer_node.children
    assert new_overlay_node not in canvas.view.children

    # old visuals should still be there, as they are reused when possible
    for overlay, vispy_overlay in old_vispy_overlays.items():
        if isinstance(overlay, CanvasOverlay):
            assert vispy_overlay.node in canvas.view.children
        else:
            assert vispy_overlay.node in layer_node.children

    layer._overlays.pop('test')
    assert new_overlay not in canvas._layer_overlay_to_visual[layer]
    assert new_overlay_node not in canvas.view.children

    viewer.layers.pop()

    # should be back to the status quo
    assert not canvas._layer_overlay_to_visual
    assert len(canvas.view.children) == view_children
    assert len(canvas.view.scene.children) == scene_children


def test_grid_mode(qt_viewer):
    viewer = qt_viewer.viewer
    canvas = qt_viewer.canvas

    viewer.dims.ndisplay = 3
    viewer.add_image(np.ones((10, 10, 10)))

    angles = 10, 20, 30  # just some nonzero stuff
    zoom = 1
    viewer.scene.camera.angles = angles
    viewer.scene.camera.zoom = zoom

    canvas.on_draw(None)

    for camera in (canvas.camera, *canvas.grid_cameras):
        np.testing.assert_allclose(camera.angles, angles)
        assert camera.zoom == zoom

    # ensure that switching to grid maintains zoom and angles
    viewer.canvas.grid.enabled = True

    canvas.on_draw(None)

    for camera in (canvas.camera, *canvas.grid_cameras):
        np.testing.assert_allclose(camera.angles, angles)
        assert camera.zoom == zoom

    viewer.canvas.grid.enabled = False

    canvas.on_draw(None)

    for camera in (canvas.camera, *canvas.grid_cameras):
        np.testing.assert_allclose(camera.angles, angles)
        assert camera.zoom == zoom

    # ensure adding/deleting/hiding layer does not cause any crashes
    # due to the overlay visual reuse shenanigans that happen
    # on grid shape changes. Also check grid shapes respond correctly.
    viewer.canvas.grid.enabled = True
    viewer.canvas.grid.stride = 2
    l1 = viewer.add_image(np.ones((10, 10, 10)))
    l2 = viewer.add_image(np.ones((10, 10, 10)))
    l3 = viewer.add_image(np.ones((10, 10, 10)))
    l1.colorbar.visible = True
    l2.colorbar.visible = True
    l3.colorbar.visible = True
    viewer.canvas.overlays.scale_bar.visible = True
    viewer.canvas.overlays.scale_bar.gridded = True
    canvas.on_draw(None)
    assert len(canvas.grid_views) == 2

    l2.visible = False
    canvas.on_draw(None)
    assert len(canvas.grid_views) == 2

    viewer.layers.pop()
    canvas.on_draw(None)
    assert len(canvas.grid_views) == 1


def test_grid_mode_draw_while_adding_layer(qt_viewer):
    """Drawing before a new layer's viewbox has overlays should not crash."""
    viewer = qt_viewer.viewer
    canvas = qt_viewer.canvas

    viewer.add_image(np.ones((10, 10)))
    viewer.canvas.grid.enabled = True
    viewer.canvas.grid.stride = 1
    scale_bar = viewer.canvas.overlays.scale_bar
    scale_bar.visible = True
    scale_bar.gridded = True

    # in the app, the dims sliders updating on a ndim change cause a redraw
    # (which may update overlay positions) before the canvas knows about
    # the new layer
    viewer.dims.events.ndim.connect(canvas._update_overlay_canvas_positions)
    viewer.add_image(np.ones((2, 10, 10)))

    vispy_scale_bars = canvas._viewer_overlay_to_visual[scale_bar]
    assert len(vispy_scale_bars) == 2
    # the new scale bar is positioned like the first one, in its own viewbox
    np.testing.assert_allclose(
        vispy_scale_bars[1].node.transform.translate,
        vispy_scale_bars[0].node.transform.translate,
    )


def test_new_overlays_use_font_size_setting(qt_viewer):
    """Overlays created after the last layer was added follow the setting."""
    viewer = qt_viewer.viewer
    canvas = qt_viewer.canvas
    get_settings().appearance.font_size = 14
    viewer.add_image(np.ones((10, 10)))

    # vispy overlays are only created once they are first made visible
    text = viewer.canvas.overlays.text
    text.visible = True
    assert canvas._viewer_overlay_to_visual[text][0]._default_font_size == 14

    # adding a layer in grid mode creates a new viewbox, and a new visual
    # for gridded overlays
    viewer.canvas.grid.enabled = True
    scale_bar = viewer.canvas.overlays.scale_bar
    scale_bar.visible = True
    scale_bar.gridded = True
    viewer.add_image(np.ones((10, 10)))

    vispy_scale_bars = canvas._viewer_overlay_to_visual[scale_bar]
    assert len(vispy_scale_bars) == 2
    assert all(vsb._default_font_size == 14 for vsb in vispy_scale_bars)


def test_tiling_canvas_overlays(qt_viewer):
    viewer = qt_viewer.viewer
    canvas = qt_viewer.canvas

    viewer.canvas.overlays.scale_bar.visible = True
    viewer.canvas.overlays.text.visible = True
    viewer.canvas.overlays.text.text = 'test'
    viewer.canvas.overlays.scale_bar.position = 'bottom_left'
    viewer.canvas.overlays.text.position = 'bottom_left'

    vispy_scale_bar = canvas._viewer_overlay_to_visual[
        viewer.canvas.overlays.scale_bar
    ][0]
    vispy_text = canvas._viewer_overlay_to_visual[viewer.canvas.overlays.text][
        0
    ]

    padding = 10.0  # currently hardcoded
    y_max, x_max = canvas.size

    scale_bar_y_size = vispy_scale_bar.y_size + padding
    scale_bar_x_size = vispy_scale_bar.x_size + padding

    text_y_size = vispy_text.y_size + padding
    text_x_size = vispy_text.x_size + padding

    # check vertical tiling works on the bottom right
    viewer.canvas.overlays.scale_bar.position = 'bottom_right'
    viewer.canvas.overlays.text.position = 'bottom_right'
    canvas._update_overlay_canvas_positions()

    np.testing.assert_almost_equal(
        vispy_text.node.transform.translate[0],
        x_max - text_x_size,
        decimal=3,
    )
    np.testing.assert_almost_equal(
        vispy_text.node.transform.translate[1],
        y_max - text_y_size - scale_bar_y_size,
        decimal=3,
    )

    # move scale bar out of the way and check tiling is updated
    viewer.canvas.overlays.scale_bar.position = 'top_right'
    canvas._update_overlay_canvas_positions()
    np.testing.assert_almost_equal(
        vispy_text.node.transform.translate[0],
        x_max - text_x_size,
        decimal=3,
    )
    np.testing.assert_almost_equal(
        vispy_text.node.transform.translate[1],
        y_max - text_y_size,
        decimal=3,
    )

    # check horizontal tiling works on the top right
    viewer.canvas.overlays.text.position = 'top_right'
    canvas._update_overlay_canvas_positions()
    np.testing.assert_almost_equal(
        vispy_text.node.transform.translate[0],
        x_max - text_x_size - scale_bar_x_size,
        decimal=3,
    )
    np.testing.assert_almost_equal(
        vispy_text.node.transform.translate[1],
        0 + padding,
        decimal=3,
    )


def test_world_units_restored_after_removing_inconsistent_layer(qt_viewer):
    """Removing a units-inconsistent layer should re-enable unit-aware rendering.

    Regression test for #8771: when a layer with pixel (dimensionless) units is added to
    a viewer that already has length-unit layers, world units become inconsistent
    and unit-aware rendering is disabled.Upon removing the inconsistent layer,
    the canvas must call _update_world_units() on the next draw so the remaining compatible
    layers resume using the shared world units.
    """
    from pint import get_application_registry

    reg = get_application_registry()

    viewer = qt_viewer.viewer
    canvas = qt_viewer.canvas

    # Two images with compatible length units (um and nm share the same
    # dimensionality; consistent world units = nm, the smaller one).
    im1 = viewer.add_image(np.zeros((10, 10)), units=('um', 'um'))
    viewer.add_image(np.zeros((10, 10)), units=('nm', 'nm'))

    # Units should be consistent after adding compatible layers.
    assert viewer.layers.extent.units is not None
    vispy_im1 = canvas.layer_to_visual[im1]

    # the vispy layer received the shared world units (nm). (not just im1's own layer units (um))
    assert vispy_im1._world_units == (reg.nm, reg.nm)

    # Add layer with incompatible units (pixels)
    labels = viewer.add_labels(np.zeros((10, 10), dtype=int))

    # Units are now inconsistent across layers; _update_world_units() sets
    # world_units=None on each vispy layer, which causes the vispy layer's
    # _world_units to fall back to its own layer-local units.
    assert viewer.layers.extent.units is None
    assert vispy_im1._world_units == (
        reg.um,
        reg.um,
    )  # im1's own layer units, not (nm, nm)

    # Remove the incompatible layer.
    viewer.layers.remove(labels)

    canvas.on_draw(None)
    assert vispy_im1.world_units == (reg.nm, reg.nm)


def test_world_units_applied_to_inserted_layer_via_layerlist_event(qt_viewer):
    from pint import get_application_registry

    reg = get_application_registry()

    viewer = qt_viewer.viewer
    canvas = qt_viewer.canvas

    viewer.add_image(np.zeros((10, 10)), units=('um', 'um'))
    image_nm = viewer.add_image(np.zeros((10, 10)), units=('nm', 'nm'))

    assert viewer.layers.extent.units == (reg.nm, reg.nm)
    assert canvas.layer_to_visual[image_nm].world_units == (reg.nm, reg.nm)


def test_inserted_layer_receives_shared_world_units_when_units_unchanged(
    qt_viewer,
):
    from pint import get_application_registry

    reg = get_application_registry()

    viewer = qt_viewer.viewer
    canvas = qt_viewer.canvas

    viewer.add_image(np.zeros((10, 10)), units=('nm', 'nm'))
    image_um = viewer.add_image(np.zeros((10, 10)), units=('um', 'um'))

    assert viewer.layers.extent.units == (reg.nm, reg.nm)
    assert canvas.layer_to_visual[image_um].world_units == (reg.nm, reg.nm)


def test_scene_graph_cleanup_skipped_on_viewer_close(
    make_napari_viewer, monkeypatch
):
    """Removing layers runs the GPU resource cleanup, closing the viewer does not."""
    gc_mock = MagicMock()
    monkeypatch.setattr('napari._vispy.canvas.gc', gc_mock)
    viewer = make_napari_viewer()
    viewer.add_image(np.zeros((10, 10)))
    viewer.add_image(np.zeros((10, 10)))

    viewer.layers.pop()
    assert gc_mock.collect.call_count == 1

    viewer.layers.clear()
    assert gc_mock.collect.call_count == 2

    viewer.add_image(np.zeros((10, 10)))
    viewer.close()
    assert gc_mock.collect.call_count == 2


def test_background_color_follows_canvas_model(qt_viewer, monkeypatch):
    viewer = qt_viewer.viewer
    scene_canvas = qt_viewer.canvas._scene_canvas

    viewer.theme = 'light'
    np.testing.assert_allclose(
        scene_canvas.bgcolor.rgba, viewer.canvas.background_color
    )
    np.testing.assert_allclose(scene_canvas.bgcolor.rgba, [1, 1, 1, 1])

    # in-place edit of the active theme
    monkeypatch.setattr(_themes['light'], 'canvas', '#ff0000')
    np.testing.assert_allclose(scene_canvas.bgcolor.rgba, [1, 0, 0, 1])

    viewer.canvas.background_color_override = 'blue'
    np.testing.assert_allclose(scene_canvas.bgcolor.rgba, [0, 0, 1, 1])

    viewer.canvas.background_color_override = None
    np.testing.assert_allclose(scene_canvas.bgcolor.rgba, [1, 0, 0, 1])
