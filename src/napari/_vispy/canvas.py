"""VispyCanvas class."""

from __future__ import annotations

import contextlib
import gc
import warnings
from functools import partial
from itertools import zip_longest
from types import MethodType
from typing import TYPE_CHECKING, Any, ClassVar, TypeGuard, cast
from weakref import WeakSet

import numpy as np
from OpenGL.error import GLError
from superqt.utils import qthrottled
from vispy.scene import Grid, SceneCanvas as SceneCanvas_, ViewBox, Widget
from vispy.util.event import Event as VispyEvent

from napari._vispy.camera import VispyCamera
from napari._vispy.overlays.base import VispyCanvasOverlay
from napari._vispy.utils.cursor import QtCursorVisual
from napari._vispy.utils.gl import get_max_texture_sizes
from napari._vispy.utils.qt_font import FontInfo, QtFontManager
from napari._vispy.utils.visual import create_vispy_overlay
from napari.components._viewer_constants import CanvasPosition
from napari.components.overlays import CanvasOverlay
from napari.settings import get_settings
from napari.utils._proxies import ReadOnlyWrapper
from napari.utils.events import disconnect_events
from napari.utils.events.event import Event
from napari.utils.interactions import (
    mouse_double_click_callbacks,
    mouse_move_callbacks,
    mouse_press_callbacks,
    mouse_release_callbacks,
    mouse_wheel_callbacks,
)
from napari.utils.key_bindings import _vispy_to_appmodel_mods
from napari.utils.mouse_event import MouseEvent, MouseEventType
from napari.utils.notifications import show_warning

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

    import numpy.typing as npt
    from qtpy.QtCore import QEvent, Qt, pyqtBoundSignal
    from qtpy.QtGui import QCursor, QImage, QKeyEvent
    from vispy.app.backends._qt import CanvasBackendDesktop
    from vispy.app.canvas import (
        DrawEvent,
        MouseEvent as VispyMouseEvent,
        ResizeEvent,
    )
    from vispy.scene import Node
    from vispy.util.event import EmitterGroup

    from napari._vispy.layers.base import VispyBaseLayer
    from napari._vispy.mouse_event import VectorF64
    from napari._vispy.overlays.base import VispyBaseOverlay
    from napari.components import ViewerModel
    from napari.components.overlays import Overlay
    from napari.layers import Layer
    from napari.utils.key_bindings import KeymapHandler


class NapariSceneCanvas(SceneCanvas_):
    """Vispy SceneCanvas used to allow for ignoring mouse wheel events with modifiers."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.events.add(mouse_leave=VispyEvent)

        orig_leaveEvent = self.native.leaveEvent

        def leaveEvent(self_: CanvasBackendDesktop, event: QEvent) -> None:
            self.events.mouse_leave()
            orig_leaveEvent(event)

        self.native.leaveEvent = MethodType(leaveEvent, self.native)

    def _process_mouse_event(self, event: MouseEvent) -> None:
        """Ignore mouse wheel events which have modifiers."""
        if event.type == 'mouse_wheel' and len(event.modifier_keys) > 0:
            return
        if event.handled:
            return
        super()._process_mouse_event(event)

    def draw_visual(
        self, visual: Node, event: DrawEvent | None = None
    ) -> None:
        try:
            super().draw_visual(visual, event=event)
        except RuntimeError as e:
            error_msg = e.args[0] if e.args else ''
            to_ignore = (
                'Cannot draw program if code has not been set',
                'Cannot set uniform when program has no code',
            )
            if any(msg in error_msg for msg in to_ignore):
                # these always happens after another (real) error is raised, and
                # they flood the traceback because they are fired on each event,
                # hiding the actual source of the problem. They are never really
                # informative, so we can safely ignore them.
                return
            if 'Shader compilation error' in error_msg:
                raise RuntimeError(
                    'Shader compilation failed. Unless you are working with custom shader code,\n'
                    'this is likely a bug in napari.\n'
                    'Please open an issue on the repository and provide this *full* stack trace.'
                ) from e
            if 'Cannot SIZE object' in error_msg:
                raise RuntimeError(
                    'The above error may be caused by a version mismatch between vispy and napari.\n'
                    'Try recreating a fresh environment and reinstalling. If that does not work,\n'
                    'please open an issue on the repository and provide this *full* stack trace.'
                ) from e
            raise


class VispyCanvas:
    """Class for our QtViewer class to interact with Vispy SceneCanvas. Also
    connects Vispy SceneCanvas events to the napari ViewerModel and vice versa.

    Parameters
    ----------
    viewer : napari.components.ViewerModel
        Napari viewer containing the rendered scene, layers, and controls.

    Attributes
    ----------
    layer_to_visual : dict(napari.layers, napari._vispy.layers)
        A mapping of the napari layers that have been added to the viewer and their corresponding vispy counterparts.
    max_texture_sizes : Tuple[int, int]
        The max textures sizes as a (2d, 3d) tuple.
    viewer : napari.components.ViewerModel
        Napari viewer containing the rendered scene, layers, and controls.
    view : vispy.scene.widgets.viewbox.ViewBox
        Rectangular widget in which a subscene is rendered.
    camera : napari._vispy.VispyCamera
        The camera class which contains both the 2d and 3d camera used to describe the perspective by which a
        scene is viewed and interacted with.
    _cursors : QtCursorVisual
        A QtCursorVisual enum with as names the names of particular cursor styles and as value either a staticmethod
        creating a bitmap or a Qt.CursorShape enum value corresponding to the particular cursor name. This enum only
        contains cursors supported by Napari in Vispy.
    _key_map_handler : napari.utils.key_bindings.KeymapHandler
        KeymapHandler handling the calling functionality when keys are pressed that have a callback function mapped.
    _last_theme_color : Optional[npt.NDArray[np.float]]
        Theme color represented as numpy ndarray of shape (4,) before theme change
        was applied.
    _overlay_to_visual : dict(napari.components.overlays, list(napari._vispy.overlays))
        A mapping of the napari overlays that are part of the viewer and their corresponding Vispy counterparts.
        The values are lists that may contain multiple elements when grid mode is enabled and overlay.gridded == True,
        associating multiple vispy visual to a single overlay model.
    _layer_overlay_to_visual : dict(napari.layers.Layer, dict(napari.components.overlays, napari._vispy.overlays))
        A mapping from each layer in the layerlist to their mappings of napari overlay->vispy counterpart.
    _scene_canvas : napari._vispy.canvas.NapariSceneCanvas
        SceneCanvas which automatically draws the contents of a scene. It is ultimately a VispySceneCanvas, but allows
        for ignoring mousewheel events with modifiers.
    """

    _instances: ClassVar[WeakSet[VispyCanvas]] = WeakSet()

    def __init__(
        self,
        viewer: ViewerModel,
        key_map_handler: KeymapHandler,
        font_manager: QtFontManager,
        font_family: str,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        # Since the base class is frozen we must create this attribute
        # before calling super().__init__().
        self._pause_scene_graph = False
        self._closing = False
        self.max_texture_sizes = None
        self._last_theme_color = None
        self._drag_press_event = None
        self._last_event = None

        self._font_info = FontInfo(face=font_family, font_manager=font_manager)
        self.viewer = viewer
        self._scene_canvas = NapariSceneCanvas(
            *args, keys=None, vsync=True, **kwargs
        )

        self.view: ViewBox = self.central_widget.add_view(border_width=0)
        self.view.order = 100  # ensure it's always drawn on top
        self.camera = VispyCamera(
            self.view, self.viewer.scene.camera, self.viewer.dims
        )

        self.grid: Grid = self.central_widget.add_grid(
            border_width=0,
        )
        self.grid_views: list[ViewBox] = []
        self.grid_cameras: list[VispyCamera] = []

        self.layer_to_visual: dict[Layer, VispyBaseLayer[Layer]] = {}
        self._viewer_overlay_to_visual: dict[
            Overlay, list[VispyBaseOverlay]
        ] = {}
        self._layer_overlay_to_visual: dict[
            Layer, dict[Overlay, VispyBaseOverlay]
        ] = {}
        self._key_map_handler = key_map_handler
        self._instances.add(self)

        self._overlay_callbacks: dict[Layer, Callable[[], None]] = {}
        self._last_viewbox_size = np.array((0, 0))
        self._needs_overlay_position_update = False
        self._needs_world_units_update = False

        self._on_bgcolor_change()

        # Call get_max_texture_sizes() here so that we query OpenGL right
        # now while we know a Canvas exists. Later calls to
        # get_max_texture_sizes() will return the same results because it's
        # using an lru_cache.
        self.max_texture_sizes = get_max_texture_sizes()

        self._update_grid_spacing()
        self._update_viewer_overlays()

        self._scene_canvas.events.ignore_callback_errors = False
        self._scene_canvas.context.set_depth_func('lequal')

        self._scene_canvas.events.key_press.connect(
            self._key_map_handler.on_key_press
        )
        self._scene_canvas.events.key_release.connect(
            self._key_map_handler.on_key_release
        )
        self._scene_canvas.events.draw.connect(self.enable_dims_play)
        self._scene_canvas.events.mouse_double_click.connect(
            self._on_mouse_double_click
        )
        self._scene_canvas.events.mouse_move.connect(
            qthrottled(self._on_mouse_move, timeout=5)
        )
        self._scene_canvas.events.mouse_press.connect(self._on_mouse_press)
        self._scene_canvas.events.mouse_release.connect(self._on_mouse_release)
        self._scene_canvas.events.mouse_wheel.connect(self._on_mouse_wheel)
        self._scene_canvas.events.mouse_leave.connect(self._on_mouse_leave)
        self._scene_canvas.events.resize.connect(self._on_vispy_size_change)
        self._scene_canvas.events.draw.connect(self.on_draw, position='last')
        self.viewer.cursor.events.style.connect(self._on_cursor)
        self.viewer.cursor.events.size.connect(self._on_cursor)

        self.viewer.events.theme.connect(self._on_bgcolor_change)
        self.viewer.canvas.events.background_color_override.connect(
            self._on_bgcolor_change
        )

        self.viewer.scene.camera.events.mouse_pan.connect(self._on_interactive)
        self.viewer.scene.camera.events.mouse_zoom.connect(
            self._on_interactive
        )
        self.viewer.scene.camera.events.zoom.connect(self._on_cursor)
        self.viewer.scene.camera.events.view_direction.connect(
            self._on_view_direction_change
        )
        self.viewer.dims.events.ndisplay.connect(
            self._on_view_direction_change
        )

        self.viewer.canvas.overlays._zoom_box.events.zoom_area.connect(
            self._on_boxzoom
        )
        self.viewer.layers.events.reordered.connect(self._update_scenegraph)
        self.viewer.layers.events.removed.connect(self._remove_layer)
        self.viewer.layers.events.begin_batch.connect(
            self._pause_scene_graph_update
        )
        self.viewer.layers.events.end_batch.connect(
            self._resume_scene_graph_update
        )
        self.viewer.layers.events.units.connect(
            self._deferred_world_units_update
        )
        self.viewer.canvas.grid.events.stride.connect(self._update_scenegraph)
        self.viewer.canvas.grid.events.shape.connect(self._update_scenegraph)
        self.viewer.canvas.grid.events.enabled.connect(self._update_scenegraph)
        self.viewer.canvas.grid.events.spacing.connect(self._update_scenegraph)
        # Keep the 3D near/far planes matched to the scene extent.
        self.viewer.layers.events.inserted.connect(self._update_camera_depth)
        self.viewer.layers.events.removed.connect(self._update_camera_depth)
        self.viewer.dims.events.ndisplay.connect(self._update_camera_depth)
        self.viewer.scene.overlays.events.added.connect(
            self._update_viewer_overlays
        )
        self.viewer.scene.overlays.events.removed.connect(
            self._update_viewer_overlays
        )
        self.viewer.scene.overlays.events.changed.connect(
            self._update_viewer_overlays
        )
        self.viewer.canvas.overlays.events.added.connect(
            self._update_viewer_overlays
        )
        self.viewer.canvas.overlays.events.removed.connect(
            self._update_viewer_overlays
        )
        self.viewer.canvas.overlays.events.changed.connect(
            self._update_viewer_overlays
        )

        self.viewer.canvas.overlay_tiling.events.connect(
            self._update_overlay_canvas_positions
        )

        self.viewer.canvas.events._overlay_positions_changed.connect(
            self._defer_canvas_overlay_position_update
        )

        self.viewer.canvas.events.size.connect(self._on_model_size_change)
        get_settings().appearance.events.font_size.connect(
            self._update_font_sizes
        )
        self.destroyed.connect(self._disconnect_events)

    @property
    def events(self) -> EmitterGroup:
        # This is backwards compatible with the old events system
        # https://github.com/napari/napari/issues/7054#issuecomment-2205548968
        return self._scene_canvas.events

    @property
    def destroyed(self) -> pyqtBoundSignal:
        return self._scene_canvas._backend.destroyed

    @property
    def native(self) -> CanvasBackendDesktop:
        """Returns the native widget of the Vispy SceneCanvas."""
        return self._scene_canvas.native

    @property
    def screen_changed(self) -> Callable:
        """Bound method returning signal indicating whether the window screen has changed."""
        return self._scene_canvas._backend.screen_changed

    def _on_bgcolor_change(self) -> None:
        self._scene_canvas.bgcolor = self.viewer.canvas.background_color

    def _disconnect_events(self) -> None:
        disconnect_events(self.viewer.events, self)
        disconnect_events(self.viewer.canvas.events, self)
        disconnect_events(self.viewer.canvas.overlays.events, self)
        disconnect_events(self.viewer.canvas.overlay_tiling.events, self)
        disconnect_events(self.viewer.scene.overlays.events, self)
        disconnect_events(self.viewer.scene.camera.events, self)
        disconnect_events(self.viewer.scene.camera.events, self)
        disconnect_events(self.viewer.layers.events, self)
        disconnect_events(self.viewer.cursor.events, self)
        disconnect_events(self._scene_canvas.events, self)
        disconnect_events(get_settings().appearance.events, self)

    @property
    def central_widget(self) -> Widget:
        """Overrides SceneCanvas.central_widget to make border_width=0"""
        if self._scene_canvas._central_widget is None:
            self._scene_canvas._central_widget = Widget(
                size=self.size,
                parent=self._scene_canvas.scene,
                border_width=0,
            )
        return self._scene_canvas._central_widget

    @property
    def size(self) -> tuple[int, int]:
        """Return canvas size as tuple (height, width) or accepts size as tuple (height, width)
        and sets Vispy SceneCanvas size as (width, height)."""
        return self._scene_canvas.size[::-1]

    @size.setter
    def size(self, size: tuple[int, int]) -> None:
        self._scene_canvas.size = size[::-1]

    @property
    def cursor(self) -> QCursor:
        """Cursor associated with native widget"""
        return self.native.cursor()

    @cursor.setter
    def cursor(self, q_cursor: QCursor | Qt.CursorShape) -> None:
        """Setting the cursor of the native widget"""
        self.native.setCursor(q_cursor)

    def _on_cursor(self) -> None:
        """Create a QCursor based on the napari cursor settings and set in Vispy."""
        cursor = self.viewer.cursor.style
        brush_overlay = self.viewer.canvas.overlays._brush_circle
        brush_overlay.visible = False

        if cursor in {'square', 'circle', 'circle_frozen'}:
            # Scale size by zoom if needed
            size = self.viewer.cursor.size
            if self.viewer.cursor.scaled:
                size *= self.viewer.scene.camera.zoom

            size = int(size)

            # make sure the square fits within the current canvas
            if (
                size < 8 or size > (min(*self.size) - 4)
            ) and cursor != 'circle_frozen':
                self.cursor = QtCursorVisual['cross'].value
            elif cursor.startswith('circle'):
                brush_overlay.size = size
                if cursor == 'circle_frozen':
                    self.cursor = QtCursorVisual['standard'].value
                    brush_overlay.position_is_frozen = True
                else:
                    self.cursor = QtCursorVisual.blank()
                    brush_overlay.position_is_frozen = False
                brush_overlay.visible = True
            else:
                self.cursor = QtCursorVisual.square(size)
        elif cursor == 'crosshair':
            self.cursor = QtCursorVisual.crosshair()
        else:
            self.cursor = QtCursorVisual[cursor].value

    def delete(self) -> None:
        """Schedules the native widget for deletion"""
        self.native.deleteLater()

    def _on_interactive(self) -> None:
        """Link interactive attributes of view and viewer."""
        # Is this should be changed or renamed?
        interactive = (
            self.viewer.scene.camera.mouse_zoom
            or self.viewer.scene.camera.mouse_pan
        )
        if self.viewer.canvas.grid.enabled:
            self.view.interactive = False
            self.grid.interactive = interactive
        else:
            self.view.interactive = interactive
            self.grid.interactive = False

    def _on_boxzoom(
        self, zoom_area: tuple[tuple[float, float], tuple[float, float]]
    ) -> None:
        """Update zoom level."""
        box_size_canvas = np.abs(
            np.diff(self.viewer.canvas.overlays._zoom_box.position, axis=0)
        )
        box_center_world = tuple(np.mean(zoom_area, axis=0))
        ratio = np.min(self._current_viewbox_size / box_size_canvas)
        self.viewer.scene.camera.zoom = self.viewer.scene.camera.zoom * np.min(
            ratio
        )
        self.viewer.scene.camera.center = box_center_world

    def _get_viewbox_at(
        self, position: np.ndarray[tuple[int], np.dtype[np.number]]
    ) -> tuple[ViewBox, tuple[int, int]] | tuple[None, None]:
        """Get the viewbox and its grid coordinates from the mouse position.

        Returns (None, None) when the view is empty (no layers).
        """
        if not self.viewer.canvas.grid.enabled:
            return self.view, (0, 0)

        # loop through all viewboxes to check whether the click is inside
        for (grid_coords, layer_indices), viewbox in zip(
            self.viewer.canvas.grid.iter_viewboxes(self.viewer.layers),
            self.grid_views,
            strict=False,
        ):
            if not layer_indices:
                # this is an empty viewbox and we never want to return it,
                # so we can just skip the check and if it is the actually clicked
                # one it will return None, None
                continue

            shifted_pos = position - viewbox.transform.translate[:2]
            if viewbox.inner_rect.contains(*shifted_pos):
                return viewbox, grid_coords

        return None, None

    @property
    def last_event(self) -> MouseEvent | None:
        return self._last_event

    def _process_mouse_event(
        self, mouse_callbacks: Callable, event: VispyMouseEvent
    ) -> None:
        """Add properties to the mouse event before passing the event to the
        napari events system. Called whenever the mouse moves or is clicked.
        As such, care should be taken to reduce the overhead in this function.
        In future work, we should consider limiting the frequency at which
        it is called.

        This method adds following:
            position: the position of the click in world coordinates.
            view_direction: a unit vector giving the direction of the camera in
                world coordinates.
            up_direction: a unit vector giving the direction of the camera that is
                up in world coordinates.
            dims_displayed: a list of the dimensions currently being displayed
                in the viewer. This comes from viewer.dims.displayed.
            dims_point: the indices for the data in view in world coordinates.
                This comes from viewer.dims.point

        Parameters
        ----------
        mouse_callbacks : Callable
            Mouse callbacks function.
        event : vispy.app.canvas.MouseEvent
            The vispy mouse event that triggered this method.

        Returns
        -------
        None
        """
        if event.pos is None:
            return

        # ensure that events which began in a specific viewbox continue to be
        # calculated based on that viewbox's coordinates
        if event.press_event is not None:
            viewbox_at = self._get_viewbox_at(event.press_event.pos)
        else:
            viewbox_at = self._get_viewbox_at(event.pos)

        self.viewer.cursor.viewbox = viewbox_at[1]

        if viewbox_at[0] is None:
            # this means we're in an empty viewbox, so do nothing
            event.handled = True
            return
        # read after the None check so the type checker knows it is set
        grid_coords = viewbox_at[1]

        if (
            event.type == 'mouse_press'
            and event.last_event is not None
            and event.last_event.type != 'mouse_release'
            and event.buttons == event.last_event.buttons
        ):
            # something went wrong and we lost the mouse release. Make an artificial one here
            # based on this same event, which will go through this whole machinery first.
            # We use the native event so that the whole vispy machinery tracking previous
            # events kicks in properly. Ideally this should be done by us eventually.
            self._scene_canvas.native.mouseReleaseEvent(event.native)

        canvas_position = tuple(event.pos[::-1])
        viewbox_pos = self.viewer.canvas_to_viewbox(
            canvas_position=canvas_position, viewbox=grid_coords
        )

        view_direction = self.viewer.scene.camera.calculate_nd_view_direction(
            ndim=self.viewer.dims.ndim,
            dims_displayed=self.viewer.dims.displayed,
            canvas_position=tuple(viewbox_pos),
            canvas_size=self._current_viewbox_size,
        )
        up_direction = self.viewer.scene.camera.calculate_nd_up_direction(
            ndim=self.viewer.dims.ndim,
            dims_displayed=self.viewer.dims.displayed,
        )
        world_position = self.viewer.canvas_to_world(
            canvas_position, grid_coords
        )

        scroll_direction = -1 if event.native.inverted() else 1
        delta = np.array(event.delta) * scroll_direction

        napari_event = MouseEvent(
            type=MouseEventType(event.type),
            button=event.button,
            buttons=event.buttons,
            delta=tuple(delta),
            modifier_keys=_vispy_to_appmodel_mods(event.modifiers),
            press_event=self._drag_press_event,
            view_direction=np.array(view_direction),
            up_direction=np.array(up_direction),
            camera_zoom=self.viewer.scene.camera.zoom,
            canvas_position=canvas_position,
            world_position=world_position,
            dims_displayed=list(self.viewer.dims.displayed),
            dims_point=list(self.viewer.dims.point),
            viewbox=grid_coords,
        )

        self._last_event = napari_event
        if self._drag_press_event is None:
            self._drag_press_event = (
                napari_event if napari_event.type == 'mouse_press' else None
            )

        # Update the cursor position
        self.viewer.cursor._view_direction = view_direction
        self.viewer.cursor.position = tuple(float(x) for x in world_position)

        # Put a read only wrapper on the event
        read_only_event = ReadOnlyWrapper(
            napari_event, exceptions=('handled',)
        )
        mouse_callbacks(self.viewer, read_only_event)

        layer = self.viewer.layers.selection.active
        if layer is not None:
            mouse_callbacks(layer, read_only_event)

        event.handled = napari_event.handled

    def _on_mouse_leave(self, event: VispyEvent | None = None) -> None:
        """Called by qt whenever the mouse leaves the canvas, so we can do somethign about it."""
        # TODO: should we actually just send a NapariMouseEvent with pos = None?
        #       This way, mousemaproviders would be able to handle it either as a normal mouse_move
        #       event, or as a separate mouse_leave event type.
        #       And/Or maybe make vispy_overlays into a mousemapprovider?
        for vispy_overlays in self._viewer_overlay_to_visual.values():
            for vispy_overlay in vispy_overlays:
                vispy_overlay._on_mouse_leave()

    def _on_mouse_double_click(self, event: VispyMouseEvent) -> None:
        """Called whenever a mouse double-click happen on the canvas

        Parameters
        ----------
        event : vispy.app.canvas.MouseEvent
            The vispy mouse event that triggered this method. The `event.type` will always be `mouse_double_click`

        Returns
        -------
        None

        Notes
        -----

        Note that this triggers in addition to the usual mouse press and mouse release.
        Therefore a double click from the user will likely triggers the following event in sequence:

             - mouse_press
             - mouse_release
             - mouse_double_click
             - mouse_release
        """
        self._process_mouse_event(mouse_double_click_callbacks, event)

    def _on_mouse_move(self, event: VispyMouseEvent) -> None:
        """Called whenever mouse moves over canvas.

        Parameters
        ----------
        event : vispy.app.canvas.MouseEvent
            The vispy mouse event that triggered this method.

        Returns
        -------
        None
        """
        self._process_mouse_event(mouse_move_callbacks, event)

    def _on_mouse_press(self, event: VispyMouseEvent) -> None:
        """Called whenever mouse pressed in canvas.

        Parameters
        ----------
        event : vispy.app.canvas.MouseEvent
            The vispy mouse event that triggered this method.

        Returns
        -------
        None
        """
        self._process_mouse_event(mouse_press_callbacks, event)

    def _on_mouse_release(self, event: VispyMouseEvent) -> None:
        """Called whenever mouse released in canvas.

        Parameters
        ----------
        event : vispy.app.canvas.MouseEvent
            The vispy mouse event that triggered this method.

        Returns
        -------
        None
        """
        self._process_mouse_event(mouse_release_callbacks, event)

    def _on_mouse_wheel(self, event: VispyMouseEvent) -> None:
        """Called whenever mouse wheel activated in canvas.

        Parameters
        ----------
        event : vispy.app.canvas.MouseEvent
            The vispy mouse event that triggered this method.

        Returns
        -------
        None
        """
        self._process_mouse_event(mouse_wheel_callbacks, event)

    @property
    def _viewbox_corners_in_world(self) -> npt.NDArray[np.floating]:
        """Location of the corners of canvas in world coordinates.

        Returns
        -------
        corners : np.ndarray
            Coordinates of top left and bottom right canvas pixel in the world.
        """
        # viewboxes are all the same for this purpose, just take the first one
        top_left = self.viewer.canvas_to_world((0, 0), (0, 0))
        bottom_right = self.viewer.canvas_to_world(
            self.viewer.canvas.viewbox_size(self.viewer.layers), (0, 0)
        )
        return np.array([top_left, bottom_right])

    def on_draw(self, event: DrawEvent | None = None) -> None:
        """Called whenever the canvas is drawn.

        This is triggered from vispy whenever new data is sent to the canvas or
        the camera is moved and is connected in the `QtViewer`.

        Parameters
        ----------
        event : vispy.app.canvas.DrawEvent
            The draw event from the vispy canvas.

        Returns
        -------
        None
        """
        # this updates camera zooms and overlay positions if necessary
        # (usually after grid mode enable when viewboxes are still degenerate)
        if not np.allclose(
            self._last_viewbox_size, self._current_viewbox_size
        ):
            self._update_grid_spacing()
            self._last_viewbox_size = np.array(self._current_viewbox_size)
            self._needs_overlay_position_update = True

        if self._needs_overlay_position_update:
            self._update_overlay_canvas_positions()
            self._needs_overlay_position_update = False

        if self._needs_world_units_update:
            self._update_world_units()
            self._needs_world_units_update = False

        # sync all cameras
        for camera in (self.camera, *self.grid_cameras):
            camera.on_draw(event)

        # A resize repaints, so defer slicing as necessary
        if self.viewer._slicing_deferred:
            return

        # The canvas corners in full world coordinates (i.e. across all layers).
        viewbox_corners_world = self._viewbox_corners_in_world
        for layer in self.viewer.layers:
            # The following condition should mostly be False. One case when it can
            # be True is when a callback connected to self.viewer.dims.events.ndisplay
            # is executed before layer._slice_input has been updated by another callback
            # (e.g. when changing self.viewer.dims.ndisplay from 3 to 2).
            displayed_sorted = sorted(layer._slice_input.displayed)
            nd = len(displayed_sorted)
            if nd > self.viewer.dims.ndisplay:
                displayed_axes = displayed_sorted
            else:
                displayed_axes = list(self.viewer.dims.displayed[-nd:])
            layer._update_draw(
                scale_factor=1 / self.viewer.scene.camera.zoom,
                corner_pixels_displayed=viewbox_corners_world[
                    :, displayed_axes
                ],
                shape_threshold=self._current_viewbox_size[::-1],
            )

    def _on_vispy_size_change(self, event: ResizeEvent) -> None:
        """Called whenever canvas is resized on the vispy/gui side.

        Parameters
        ----------
        event : vispy.app.canvas.ResizeEvent
            The vispy event that triggered this method.

        Returns
        -------
        None
        """
        with self.viewer.canvas.events.size.blocker(
            self._on_vispy_size_change
        ):
            self.viewer.canvas.size = self.size

    def _on_model_size_change(self) -> None:
        """Called whenever the canvas model size is set to a new value."""
        with self._scene_canvas.events.resize.blocker(
            self._on_model_size_change
        ):
            self.size = self.viewer.canvas.size

    def add_layer_visual_mapping(
        self, napari_layer: Layer, vispy_layer: VispyBaseLayer
    ) -> None:
        """Maps a napari layer to its corresponding vispy layer and sets the parent scene of the vispy layer.

        Parameters
        ----------
        napari_layer :
            Any napari layer, the layer type is the same as the vispy layer.
        vispy_layer :
            Any vispy layer, the layer type is the same as the napari layer.

        Returns
        -------
        None
        """
        self.layer_to_visual[napari_layer] = vispy_layer
        self._layer_overlay_to_visual[napari_layer] = {}

        napari_layer.events.visible.connect(self._update_scenegraph)
        overlay_callback = partial(self._update_layer_overlays, napari_layer)
        napari_layer.events.visible.connect(overlay_callback)
        napari_layer._overlays.events.added.connect(overlay_callback)
        napari_layer._overlays.events.removed.connect(overlay_callback)
        napari_layer._overlays.events.changed.connect(overlay_callback)
        napari_layer.events.units.connect(self._deferred_world_units_update)
        self._overlay_callbacks[napari_layer] = overlay_callback
        self._deferred_world_units_update()

        # we need to trigger _on_matrix_change once after adding the overlays so that
        # all children nodes are assigned the correct transforms
        vispy_layer._on_matrix_change()
        # also make sure we communicate update the view direction of the new layer
        # (needed e.g for lighting by mesh)
        self._on_view_direction_change()
        self._update_font_sizes()
        self._update_scenegraph()

    def _on_view_direction_change(self) -> None:
        """Update view direction for anything in vispy that requires this information."""
        # take displayed up and view directions and flip zyx for vispy
        if self.viewer.dims.ndisplay == 2:
            view = np.array((0, 0, -1))
            up = np.array((0, -1, 0))
        else:
            # flip to vispy xyz from napari zyx
            view = np.array(self.viewer.scene.camera.view_direction[::-1])
            up = np.array(self.viewer.scene.camera.up_direction[::-1])

        for vispy_layer in self.layer_to_visual.values():
            vispy_layer._on_view_direction_change(view, up)
            vispy_layer.node.update()

    def _deferred_world_units_update(self) -> None:
        """Defer the world units update until the next draw event."""
        self._needs_world_units_update = True

    def _update_world_units(self) -> None:
        """Update the units of the canvas and all layers."""
        units = self.viewer.layers.extent.units
        if units is None and len(self.viewer.layers) > 0:
            show_warning(
                'Inconsistent units across layers; units will not be used for rendering.'
            )
        for vispy_layer in self.layer_to_visual.values():
            vispy_layer.world_units = units
        for vispy_overlays in self._viewer_overlay_to_visual.values():
            for vispy_overlay in vispy_overlays:
                if hasattr(vispy_overlay, '_on_unit_change'):
                    vispy_overlay._on_unit_change()

    def _remove_layer(self, event: Event) -> None:
        """Upon receiving event closes the Vispy visual, deletes it and reorders the still existing layers.

        Parameters
        ----------
        event : napari.utils.events.event.Event
            The event causing a particular layer to be removed

        Returns
        -------
        None
        """
        layer = event.value
        disconnect_events(layer.events, self)
        disconnect_events(layer.events, self._overlay_callbacks[layer])
        disconnect_events(
            layer._overlays.events, self._overlay_callbacks[layer]
        )

        layer.events.units.disconnect(self._deferred_world_units_update)
        del self._overlay_callbacks[layer]

        vispy_layer = self.layer_to_visual.pop(layer)
        disconnect_events(self.viewer.scene.camera.events, vispy_layer)
        vispy_layer.close()
        del vispy_layer

        self._update_layer_overlays(layer)
        del self._layer_overlay_to_visual[layer]

        self._deferred_world_units_update()
        if self._pause_scene_graph:
            return
        self._clean_and_update_scenegraph()

    def _clean_and_update_scenegraph(self) -> None:
        if self._closing:
            # The canvas is deleted together with the viewer window, so there
            # is no scene graph to update. This also skips the full garbage
            # collection below, which is slow when many objects are alive.
            return

        # Critical two-step fix for Windows OpenGL access violation bug
        # This prevents the race condition where scenegraph updates occur while
        # GPU resources from the removed layer are still being processed/deleted.

        # Step 1: Force immediate garbage collection of OpenGL resources
        # When vispy_layer.close() is called above, it marks OpenGL objects (textures,
        # buffers, etc.) for deletion, but Python's garbage collector may not run
        # immediately. On some Windows OpenGL drivers (especially NVIDIA cards),
        # this can leave "dangling" OpenGL resource references.
        gc.collect()

        # Step 2: Synchronize the OpenGL command queue
        # Layer removal involves deleting GPU textures, buffers, and shader programs/
        # The subsequent _update_scenegraph() call rebuilds the scene graph with new GPU resources.
        # If the GPU is still processing deletion commands from the removed layer, it can lead to
        # memory access violations when the scene graph is updated with new resources.
        # finish() ensures complete GPU synchronization before proceeding
        with contextlib.suppress(AttributeError, GLError):
            # need to suppress the error because of implementation details of vispy
            self._scene_canvas.context.finish()

        self._update_scenegraph()

    def _reorder_layers(self) -> None:
        """When the list is reordered, propagate changes to draw order."""
        if self.viewer.canvas.grid.enabled:
            for _, layer_indices in self.viewer.canvas.grid.iter_viewboxes(
                self.viewer.layers
            ):
                if not layer_indices:
                    continue
                layers = [self.viewer.layers[idx] for idx in layer_indices]
                self._reorder_layers_in_the_same_view(layers)
        else:
            self._reorder_layers_in_the_same_view(self.viewer.layers)

    def _reorder_layers_in_the_same_view(
        self, layers: Iterable[Layer]
    ) -> None:
        first_visible_found = False

        for i, layer in enumerate(layers):
            vispy_layer = self.layer_to_visual[layer]
            vispy_layer.order = i

            # the bottommost visible layer needs special treatment for blending
            if layer.visible and not first_visible_found:
                vispy_layer.first_visible = True
                first_visible_found = True
            else:
                vispy_layer.first_visible = False
            vispy_layer._on_blending_change()

        self._defer_canvas_overlay_position_update()

        self._scene_canvas._draw_order.clear()
        self._scene_canvas.update()

    def _defer_canvas_overlay_position_update(self) -> None:
        self._needs_overlay_position_update = True

    def _connect_canvas_overlay_events(self, overlay: Overlay) -> None:
        overlay.events.position.connect(
            self._update_overlay_canvas_positions, unique=True
        )
        overlay.events.visible.connect(
            self._update_overlay_canvas_positions, unique=True
        )
        overlay.events.gridded.connect(
            self._update_viewer_overlays, unique=True
        )

    def _disconnect_canvas_overlay_events(self, overlay: Overlay) -> None:
        overlay.events.position.disconnect(
            self._update_overlay_canvas_positions
        )
        overlay.events.visible.disconnect(
            self._update_overlay_canvas_positions
        )
        overlay.events.gridded.disconnect(self._update_viewer_overlays)

    def _create_or_update_vispy_overlay(
        self,
        overlay: Overlay,
        vispy_overlay: VispyBaseOverlay | None,
        parent: Node,
        **kwargs: Any,
    ) -> VispyBaseOverlay:
        if vispy_overlay is None:
            vispy_overlay = create_vispy_overlay(
                overlay=overlay,
                font_info=self._font_info,
                viewer=self.viewer,
                parent=parent,
                **kwargs,
            )
            vispy_overlay.set_default_font_size(
                get_settings().appearance.font_size
            )
        else:
            vispy_overlay.node.parent = parent
            if isinstance(vispy_overlay, VispyCanvasOverlay):
                vispy_overlay._on_box_change()
        return vispy_overlay

    def _update_viewer_overlays(self) -> None:
        """Update the viewer's overlay visuals."""
        all_overlays = set(self.viewer.scene.overlays.values()) | set(
            self.viewer.canvas.overlays.values()
        )
        # delete outdated overlays
        for overlay in set(self._viewer_overlay_to_visual) - set(all_overlays):
            if isinstance(overlay, CanvasOverlay):
                self._disconnect_canvas_overlay_events(overlay)
            vispy_overlays = self._viewer_overlay_to_visual.pop(overlay)
            for vispy_overlay in vispy_overlays:
                vispy_overlay.close()

        # go through all overlays and ensure there are the exact amount of
        # corresponding visuals depending on number of views to display
        for overlay in all_overlays:
            # only create overlays when they are visible. If not, we connect the visible
            # event of this overlay to this method until it's finally visible
            if not overlay.visible:
                overlay.events.visible.connect(
                    self._update_viewer_overlays, unique=True
                )
                continue
            overlay.events.visible.disconnect(self._update_viewer_overlays)

            canvas_overlay = isinstance(overlay, CanvasOverlay)
            if canvas_overlay:
                self._connect_canvas_overlay_events(overlay)

            vispy_overlays = self._viewer_overlay_to_visual.setdefault(
                overlay, []
            )

            gridded = (
                self.viewer.canvas.grid.enabled
                and (not canvas_overlay or overlay.gridded)
                and len(self.viewer.layers)
            )

            # delete redundant vispy overlays (always keep 1)
            _, occupied_viewboxes = self.viewer.canvas.grid._viewbox_groups(
                self.viewer.layers
            )
            n_views_to_populate = (
                len(occupied_viewboxes) or 1 if gridded else 1
            )
            while len(vispy_overlays) > n_views_to_populate:
                vispy_overlays.pop().close()

            # create, or update parent if existing
            if gridded:
                for ((row, col), layer_indices), vispy_overlay in zip_longest(
                    self.viewer.canvas.grid.iter_viewboxes(self.viewer.layers),
                    list(vispy_overlays),
                ):
                    if not layer_indices:
                        # no overlays should be displayed in empty viewboxes
                        continue

                    viewbox: ViewBox = self.grid[row, col]
                    vispy_overlay = self._create_or_update_vispy_overlay(
                        overlay=overlay,
                        vispy_overlay=vispy_overlay,
                        parent=viewbox if canvas_overlay else viewbox.scene,
                    )
                    if vispy_overlay not in vispy_overlays:
                        vispy_overlays.append(vispy_overlay)
            else:
                viewbox = self.view
                vispy_overlay = vispy_overlays[0] if vispy_overlays else None
                vispy_overlay = self._create_or_update_vispy_overlay(
                    overlay=overlay,
                    vispy_overlay=vispy_overlay,
                    parent=viewbox if canvas_overlay else viewbox.scene,
                )
                if vispy_overlay not in vispy_overlays:
                    vispy_overlays.append(vispy_overlay)

        self._update_overlay_canvas_positions()

    def _update_layer_overlays(self, layer: Layer) -> None:
        """Update the overlay visuals for each layer in the canvas.

        Also ensures that overlays are properly assigned parents depending on
        their class (canvas vs scene overlays).
        """
        overlay_to_visual = self._layer_overlay_to_visual.setdefault(layer, {})
        # if strid is 1, layer is enabled and if layer not visible
        should_remove = (
            self.viewer.canvas.grid.enabled
            and abs(self.viewer.canvas.grid.stride) == 1
            and not layer.visible
        )

        # delete outdated overlays
        if layer not in self.viewer.layers or should_remove:
            to_remove = set(layer._overlays.values())
        else:
            to_remove = set(overlay_to_visual.keys()) - set(
                layer._overlays.values()
            )

        for overlay in to_remove:
            if isinstance(overlay, CanvasOverlay):
                self._disconnect_canvas_overlay_events(overlay)
            if vispy_overlay := overlay_to_visual.pop(overlay, None):
                vispy_overlay.close()

        if layer not in self.viewer.layers or should_remove:
            # we're just removing all the overlays of this layer, so we're done here
            return

        callback = self._overlay_callbacks[layer]
        for overlay in layer._overlays.values():
            # only create overlays when they are visible. If not, we connect the visible
            # event of this overlay to this method until it's finally visible
            if not overlay.visible:
                overlay.events.visible.connect(callback, unique=True)

                continue

            overlay.events.visible.disconnect(callback)

            vispy_overlay = overlay_to_visual.get(overlay, None)

            if isinstance(overlay, CanvasOverlay):
                self._connect_canvas_overlay_events(overlay)

                if self.viewer.canvas.grid.enabled:
                    row, col = self.viewer.canvas.grid.position(
                        self.viewer.layers.index(layer),
                        layers=self.viewer.layers,
                    )
                    if row == -1:
                        # layer is hidden/excluded from grid — detach any existing overlay
                        if vispy_overlay is not None:
                            vispy_overlay.node.parent = None
                        continue
                    parent = self.grid[row, col]
                else:
                    parent = self.view
            else:
                parent = self.layer_to_visual[layer].node

            vispy_overlay = self._create_or_update_vispy_overlay(
                overlay=overlay,
                vispy_overlay=vispy_overlay,
                parent=parent,
                layer=layer,
            )

            overlay_to_visual[overlay] = vispy_overlay

        self._update_overlay_canvas_positions()

    def _get_ordered_visible_canvas_overlays(
        self,
    ) -> Iterator[tuple[CanvasOverlay, VispyCanvasOverlay, int | None]]:
        """
        Iterator over visible canvas overlays by grid viewbox, in tiling order.

        Returns a tuple containing the overlay model, its matching visual, and
        the index of the view in the grid where the overlay should be displayed.
        The view `None` is special cased to refer to the base, non-gridded view.

        Note that some canvas overlays do no use CanvasPosition, but are instead
        free-floating (such as the cursor overlay), so those are skipped
        """

        def is_visible_tileable(overlay: Overlay) -> TypeGuard[CanvasOverlay]:
            return (
                isinstance(overlay, CanvasOverlay)
                and overlay.visible
                and overlay.position in list(CanvasPosition)
            )

        def is_gridded(overlay: CanvasOverlay) -> bool:
            return bool(
                overlay.gridded
                and self.viewer.canvas.grid.enabled
                and len(self.viewer.layers)
            )

        # first the base view: non-gridded viewer overlays which appear
        # "on top of" the main canvas
        for overlay, vispy_overlays in self._viewer_overlay_to_visual.items():
            if (
                vispy_overlays
                and is_visible_tileable(overlay)
                and not is_gridded(overlay)
            ):
                # the visual of a CanvasOverlay is always a VispyCanvasOverlay
                canvas_visual = cast(VispyCanvasOverlay, vispy_overlays[0])
                yield overlay, canvas_visual, None

        # then gridded viewer overlays and layer overlays, by viewbox, in order
        for viewbox_idx, (_, layer_indices) in enumerate(
            self.viewer.canvas.grid.iter_viewboxes(self.viewer.layers),
        ):
            if not layer_indices:
                # last empty boxes of the grid
                break

            # if grid is disabled, this loop runs once and we put everything
            # in the base (None) viewbox
            view = (
                viewbox_idx
                if self.viewer.canvas.grid.enabled and len(self.viewer.layers)
                else None
            )

            for (
                overlay,
                vispy_overlays,
            ) in self._viewer_overlay_to_visual.items():
                if (
                    vispy_overlays
                    and is_visible_tileable(overlay)
                    and is_gridded(overlay)
                ):
                    if viewbox_idx >= len(vispy_overlays):
                        # a layer is being added (e.g. a redraw caused by the
                        # dims sliders updating) and its viewbox has no
                        # overlays yet; `_update_scenegraph` will position
                        # them once it is done
                        continue
                    canvas_visual = cast(
                        VispyCanvasOverlay, vispy_overlays[viewbox_idx]
                    )
                    yield overlay, canvas_visual, view

            # we want to ensure that the tiling of layer overlays always looks
            # the same as the llayerlist order, so we reverse the direction for
            # some cases
            overlays_by_tiling_order: dict[
                str,
                list[tuple[CanvasOverlay, VispyCanvasOverlay, int | None]],
            ] = {'direct': [], 'reversed': []}

            # layer overlays are always "gridded"
            # (they always appear in the same viewbox as the layer itself)
            for layer_idx in layer_indices:
                layer = self.viewer.layers[layer_idx]
                for (
                    overlay,
                    vispy_overlay,
                ) in self._layer_overlay_to_visual.get(layer, {}).items():
                    if not isinstance(overlay, CanvasOverlay):
                        continue
                    if layer.visible and is_visible_tileable(overlay):
                        canvas_visual = cast(VispyCanvasOverlay, vispy_overlay)
                        if (
                            '_left' in overlay.position
                            and getattr(
                                self.viewer.canvas.overlay_tiling,
                                str(overlay.position),
                            )
                            == 'horizontal'
                        ) or (
                            'top_' in overlay.position
                            and getattr(
                                self.viewer.canvas.overlay_tiling,
                                str(overlay.position),
                            )
                            == 'vertical'
                        ):
                            direction = 'reversed'
                        else:
                            direction = 'direct'
                        overlays_by_tiling_order[direction].append(
                            (overlay, canvas_visual, view)
                        )

            yield from reversed(overlays_by_tiling_order['reversed'])
            yield from overlays_by_tiling_order['direct']

    def _update_overlay_canvas_positions(
        self, event: Event | None = None
    ) -> None:
        x_padding, y_padding = self.viewer.canvas.overlay_tiling.padding
        x_offset_total = {}
        y_offset_total = {}
        for (
            overlay,
            vispy_overlay,
            view,
        ) in self._get_ordered_visible_canvas_overlays():
            x_offset_total.setdefault(
                view, dict.fromkeys(CanvasPosition, x_padding)
            )
            y_offset_total.setdefault(
                view, dict.fromkeys(CanvasPosition, y_padding)
            )

            x_offset = x_offset_total[view][overlay.position]
            y_offset = y_offset_total[view][overlay.position]

            # add offset to the following overlays based on tiling direction
            if (
                getattr(
                    self.viewer.canvas.overlay_tiling, str(overlay.position)
                )
                == 'horizontal'
            ):
                x_offset_total[view][overlay.position] += (
                    vispy_overlay.x_size + x_padding
                )
            else:
                y_offset_total[view][overlay.position] += (
                    vispy_overlay.y_size + y_padding
                )

            # position the overlay in the canvas
            # if the overlay is in a grid viewbox, use the viewbox size
            if view is None:
                y_max, x_max = self.size
            else:
                x_max, y_max = self._current_viewbox_size
            position = overlay.position

            x = y = 0.0
            if 'top' in position:
                y = y_offset
            elif 'middle' in position:
                y = y_max / 2 - vispy_overlay.y_size / 2
            elif 'bottom' in position:
                y = y_max - vispy_overlay.y_size - y_offset

            if 'left' in position:
                x = x_offset
            elif 'right' in position:
                x = x_max - vispy_overlay.x_size - x_offset
            elif 'center' in position:
                x = x_max / 2 - vispy_overlay.x_size / 2

            vispy_overlay.node.transform.translate = [x, y, 0, 0]

        self._needs_overlay_position_update = False

    def _update_font_sizes(self, *, font_size: int | None = None) -> None:
        if font_size is None:
            font_size = get_settings().appearance.font_size
        for vispy_overlays in self._viewer_overlay_to_visual.values():
            for vispy_overlay in vispy_overlays:
                vispy_overlay.set_default_font_size(font_size)
        for overlay_to_visual in self._layer_overlay_to_visual.values():
            for vispy_overlay in overlay_to_visual.values():
                vispy_overlay.set_default_font_size(font_size)
        for vispy_layer in self.layer_to_visual.values():
            vispy_layer.set_default_font_size(font_size)

    def _calculate_view_direction(
        self, event_pos: np.ndarray[tuple[int], np.dtype[np.number]]
    ) -> VectorF64 | None:
        """calculate view direction by ray shot from the camera"""
        # this method is only implemented for 3 dimension
        if self.viewer.dims.ndisplay == 2:
            return None

        if self.viewer.dims.ndim == 2:
            return self.viewer.scene.camera.calculate_nd_view_direction(
                self.viewer.dims.ndim, self.viewer.dims.displayed
            )
        x, y = event_pos
        w, h = self.size
        nd = self.viewer.dims.ndisplay

        view = self._get_viewbox_at(event_pos)[0] or self.view
        # combine the viewbox transform wit the scene transform
        # so each viewbox in grid mode maps back to the main scene
        transform = view.transform * view.scene.transform

        # map click pos to scene coordinates
        click_scene = transform.imap([x, y, 0, 1])
        # canvas center at infinite far z- (eye position in canvas coordinates)
        eye_canvas = [w / 2, h / 2, -1e10, 1]
        # map eye pos to scene coordinates
        eye_scene = transform.imap(eye_canvas)
        # homogeneous coordinate to cartesian
        click_scene = click_scene[0:nd] / click_scene[nd]
        # homogeneous coordinate to cartesian
        eye_scene = eye_scene[0:nd] / eye_scene[nd]

        # calculate direction of the ray
        d = click_scene - eye_scene
        d = d[0:nd]
        d = d / np.linalg.norm(d)
        # xyz to zyx
        d_reversed: list[float] = list(d[::-1])
        # convert to nd view direction
        view_direction_nd = np.zeros(self.viewer.dims.ndim, dtype=np.float64)
        view_direction_nd[list(self.viewer.dims.displayed)] = d_reversed
        return view_direction_nd

    def screenshot(self) -> QImage:
        """Return a QImage based on what is shown in the viewer."""
        # Run on_draw before grabbing the frame. grabFramebuffer does fire the draw
        # event, but on_draw is connected last, so it runs after vispy has rendered
        # and its updates (e.g. overlay positions, multiscale level)
        # would miss this frame.
        self.on_draw(None)
        return self.native.grabFramebuffer()

    def dispatch_key_press(self, event: QKeyEvent) -> None:
        """Send a Qt key press from outside the canvas to napari's key bindings.

        Used by widgets that hold focus around the canvas (``QtViewer``, the
        main window) so they don't need to know how the backend converts
        and emits key events.
        """
        self._scene_canvas._backend._keyEvent(
            self._scene_canvas.events.key_press, event
        )

    def dispatch_key_release(self, event: QKeyEvent) -> None:
        """Send a Qt key release from outside the canvas to napari's key bindings.

        See :meth:`dispatch_key_press`.
        """
        self._scene_canvas._backend._keyEvent(
            self._scene_canvas.events.key_release, event
        )

    def _update_camera_depth(self, event: Event | None = None) -> None:
        """When the layer extents change, update the camera depth.

        The camera depth is the difference between the near clipping plane
        and the far clipping plane in a scene. If they are set too high
        relative to the actual depth of a scene, precision issues can arise
        in the depth of objects in the scene, with objects at the back
        seeming to pop to the front.

        See: https://github.com/napari/napari/issues/2138
        """
        if self.viewer.dims.ndisplay == 2:
            # don't bother updating 3D camera if we're not using it
            return
        # otherwise, set depth to diameter of displayed dimensions
        extent = self.viewer.layers.extent
        # we add a step because the difference is *right* at the point
        # coordinates, not accounting for voxel size:
        # >>> viewer.add_image(np.random.random((2, 3, 4, 5)))
        # >>> viewer.layers.extent
        # Extent(
        #     data=None,
        #     world=array([[0., 0., 0., 0.],
        #                  [1., 2., 3., 4.]]),
        #     step=array([1., 1., 1., 1.]),
        # )
        extent_all = extent.world[1] - extent.world[0] + extent.step
        extent_displayed = extent_all[list(self.viewer.dims.displayed)]
        diameter = np.linalg.norm(extent_displayed)
        # Use 128x the diameter to avoid aggressive near- and far-plane
        # clipping in perspective projection, while still preserving enough
        # bit depth in the depth buffer to avoid artifacts. See discussion at:
        # https://github.com/napari/napari/pull/7529#issuecomment-2594203871
        #
        # If depth_value becomes too large, the projection matrix entry
        # M[2,2] = -(f+n)/(f-n) rounds to exactly -1.0 in float32
        # (vispy builds the frustum in float32), making the far-plane
        # inverse singular and breaking volume raycasting (renders black).
        # Vispy sets far/near = depth_value * 10, so we cap at
        # depth_value < 2 / (10 * float32_eps). See
        # https://github.com/vispy/vispy/blob/0a6da357/vispy/scene/cameras/perspective.py#L322
        max_depth = 2.0 / (10.0 * np.finfo(np.float32).eps)
        for camera in (self.camera, *self.grid_cameras):
            camera._3D_camera.depth_value = min(128 * diameter, max_depth)

    def enable_dims_play(self, *args: Any) -> None:
        """Enable playing of animation. False if awaiting a draw event"""
        self.viewer.dims._play_ready = True

    def _init_or_update_grid(self) -> None:
        # grid are really not designed to be reset, so we have to replace it
        # when necessary (every time the grid shape changes)
        if self.grid.grid_size == self.viewer.canvas.grid.actual_shape(
            self.viewer.layers
        ):
            return

        for camera in self.grid_cameras:
            self._scene_canvas.events.draw.disconnect(camera.on_draw)
            camera._2D_camera.parent = None
            camera._3D_camera.parent = None
        self.grid_cameras.clear()
        self.grid_views.clear()
        self.grid.parent = None

        self.grid = self.central_widget.add_grid(border_width=0)

        for (row, col), _ in self.viewer.canvas.grid.iter_viewboxes(
            self.viewer.layers,
        ):
            view = self.grid[row, col]
            # any border_color != None will add a padding of +1
            # see https://github.com/vispy/vispy/issues/1492
            view.border_width = 0
            view.border_color = None

            camera = VispyCamera(
                view, self.viewer.scene.camera, self.viewer.dims
            )
            self.grid_views.append(view)
            self.grid_cameras.append(camera)

        # New grid cameras start at vispy's default depth; match the scene.
        self._update_camera_depth()

    def _update_scenegraph(self, event: Event | None = None) -> None:
        if self._pause_scene_graph or any(
            layer not in self.layer_to_visual for layer in self.viewer.layers
        ):
            return
        with self._scene_canvas.events.draw.blocker():
            if self.viewer.canvas.grid.enabled:
                self._init_or_update_grid()
                self._setup_layer_views_in_grid()
                self._update_grid_spacing()
            else:
                self._setup_single_view()

            self._reorder_layers()
            self._update_viewer_overlays()
            for layer in self.viewer.layers:
                self._update_layer_overlays(layer)
            self._on_interactive()
        self.on_draw()

    def _setup_single_view(self) -> None:
        for vispy_layer in self.layer_to_visual.values():
            vispy_layer.node.parent = self.view.scene

    def _setup_layer_views_in_grid(self) -> None:
        for (
            row,
            col,
        ), layer_indices in self.viewer.canvas.grid.iter_viewboxes(
            self.viewer.layers,
        ):
            view = self.grid[row, col]

            for idx in layer_indices:
                napari_layer = self.viewer.layers[idx]
                vispy_layer = self.layer_to_visual[napari_layer]
                vispy_layer.node.parent = view.scene

    @property
    def _current_viewbox_size(self) -> tuple[int, int]:
        """Get the actual size of the viewboxes in pixels.

        If grid is not enabled, this returns the size of the canvas.
        If grid is enabled, this returns the size of the viewboxes; note that
        these can be degenerate if `on_draw` hasn't been called yet!

        Returns
        -------
        tuple[float, float]
            The size of the viewbox(es) in pixels (width, height)
        """
        if self.viewer.canvas.grid.enabled and self.grid_views:
            return self.grid_views[0].rect.size

        return self.view.rect.size

    def _update_grid_spacing(self) -> None:
        """Update the grid spacing with a validated spacing value.

        This method computes the raw spacing based on the current canvas size
        and validates it against the maximum safe spacing. If the raw spacing
        exceeds the maximum safe spacing, it is reduced to the maximum safe value
        and a warning is issued to the user.
        """
        # TODO: this should be all handled on the grid model ideally, using validators
        raw_spacing = self.viewer.canvas.grid._compute_canvas_spacing_raw(
            self._scene_canvas.size,
            layers=self.viewer.layers,
        )
        safe_spacing = self.viewer.canvas.grid._compute_canvas_spacing(
            self._scene_canvas.size,
            layers=self.viewer.layers,
        )

        if raw_spacing > safe_spacing:
            warnings.warn(
                f'Grid spacing of {raw_spacing:.1f} pixels is too large and has been '
                f'reduced to {safe_spacing:.1f} pixels to prevent viewboxes from '
                'becoming too small. Consider using a smaller spacing value or '
                'increasing the canvas size.',
                UserWarning,
                stacklevel=2,
            )
            # this shouldn't cause an infinite loop cause now the spacing is fixed!
            self.viewer.canvas.grid.spacing = safe_spacing

        self.grid.spacing = safe_spacing

    def _pause_scene_graph_update(self) -> None:
        self._pause_scene_graph = True

    def _resume_scene_graph_update(self) -> None:
        self._pause_scene_graph = False
        self._clean_and_update_scenegraph()

    def font_info(self) -> FontInfo:
        """Get the vispy visual for a given overlay."""
        return self._font_info
