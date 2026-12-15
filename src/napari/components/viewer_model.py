from __future__ import annotations

import inspect
import itertools
import logging
import os
import warnings
from collections.abc import (
    Generator,
    Iterable,
    Iterator,
    Mapping,
    MutableMapping,
    Sequence,
)
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    Union,
    cast,
)
from urllib.parse import urlparse

import numpy as np
from pydantic import Field, PrivateAttr, field_validator
from typing_extensions import deprecated

from napari import layers
from napari.components._layer_slicer import _LayerSlicer
from napari.components._viewer_mouse_bindings import (
    dims_scroll,
    double_click_to_zoom,
    drag_to_zoom,
    layers_scroll,
    update_crosshair_position,
    update_status_from_cursor,
)
from napari.components.canvas import Canvas
from napari.components.cursor import Cursor
from napari.components.dims import Dims
from napari.components.layerlist import LayerList
from napari.components.scene import Scene
from napari.components.tooltip import Tooltip
from napari.errors import (
    MultipleReaderError,
    NoAvailableReaderError,
    ReaderPluginError,
)
from napari.layers import (
    Image,
    Labels,
    Layer,
    Points,
    Shapes,
    Surface,
    Tracks,
    Vectors,
)
from napari.layers._scalar_field import ScalarFieldBase
from napari.layers._source import Source, layer_source
from napari.layers.image._image_key_bindings import image_fun_to_mode
from napari.layers.image._image_utils import guess_labels
from napari.layers.labels._labels_key_bindings import labels_fun_to_mode
from napari.layers.points._points_key_bindings import points_fun_to_mode
from napari.layers.shapes._shapes_key_bindings import shapes_fun_to_mode
from napari.layers.surface._surface_key_bindings import surface_fun_to_mode
from napari.layers.tracks._tracks_key_bindings import tracks_fun_to_mode
from napari.layers.utils.stack_utils import split_channels
from napari.layers.vectors._vectors_key_bindings import vectors_fun_to_mode
from napari.plugins import _npe2
from napari.plugins.utils import get_preferred_reader
from napari.settings import get_settings
from napari.types import (
    FullLayerData,
    LayerData,
    LayerTypeName,
    PathLike,
    PathOrPaths,
    SampleData,
)
from napari.utils._register import create_add_method
from napari.utils.action_manager import action_manager
from napari.utils.camera_orientations import (
    HorizontalAxisOrientation,
    VerticalAxisOrientation,
)
from napari.utils.colormaps import ensure_colormap
from napari.utils.events import (
    Event,
    EventedModel,
    disconnect_events,
)
from napari.utils.key_bindings import KeymapProvider
from napari.utils.misc import ensure_list_of_layer_data_tuple, is_sequence
from napari.utils.mouse_bindings import MousemapProviderPydantic
from napari.utils.progress import progress
from napari.utils.theme import available_themes, is_theme_available
from napari.utils.transforms import Affine

if TYPE_CHECKING:
    from npe2.types import SampleDataCreator
    from numpy import typing as npt

    from napari.components.camera import Camera
    from napari.components.grid import GridCanvas
    from napari.components.overlays import (
        CanvasAxesOverlay,
        ScaleBarOverlay,
        SceneAxesOverlay,
        TextOverlay,
    )

DEFAULT_THEME = 'dark'
EXCLUDE_DICT = {
    'keymap',
    '_mouse_wheel_gen',
    '_mouse_move_gen',
    '_mouse_drag_gen',
    '_persisted_mouse_event',
    'mouse_move_callbacks',
    'mouse_drag_callbacks',
    'mouse_wheel_callbacks',
}
EXCLUDE_JSON = EXCLUDE_DICT.union({'layers', 'active_layer'})
Dict = dict  # rename, because ViewerModel has method dict

__all__ = ['ViewerModel', 'valid_add_kwargs']


logger = logging.getLogger(__name__)


def _current_theme() -> str:
    return get_settings().appearance.theme


def _validate_paths_exist(paths: list[PathLike]) -> None:
    """Raise FileNotFoundError if any local (non-URL) path does not exist."""
    for p in paths:
        p_str = str(p)
        parsed = urlparse(p_str)
        if not (parsed.scheme and parsed.netloc) and not Path(p_str).exists():
            raise FileNotFoundError(f'Path {p_str!r} does not exist.')


# KeymapProvider & MousemapProvider should eventually be moved off the ViewerModel
class ViewerModel(KeymapProvider, MousemapProviderPydantic, EventedModel):
    """Viewer containing the rendered scene, layers, and controlling elements
    including dimension sliders, and control bars for color limits.

    Parameters
    ----------
    title : string
        The title of the viewer window.
    ndisplay : {2, 3}
        Number of displayed dimensions.
    order : tuple of int
        Order in which dimensions are displayed where the last two or last
        three dimensions correspond to row x column or plane x row x column if
        ndisplay is 2 or 3.
    axis_labels : list of str
        Dimension names.

    Attributes
    ----------
    canvas : napari.components.canvas.Canvas
        The canvas model, controlling grid mode and canvas overlays.

        .. versionadded:: 0.9.0
    dims : napari.components.dims.Dimensions
        Contains axes, indices, dimensions and sliders.
    help: str
        A help message of the viewer model
    layers : napari.components.layerlist.LayerList
        List of contained layers.
    scene : napari.components.scene.Scene
        The scene model, controlling the camera and scene overlays.

        .. versionadded:: 0.9.0
    theme: str
        Name of the Napari theme of the viewer
    title: str
        The title of the viewer model
    tooltip: napari.components.tooltip.Tooltip
        A tooltip showing extra information on the cursor
    window : napari._qt.qt_main_window.Window
        Parent window.
    _layer_slicer: napari.components._layer_slicer._Layer_Slicer
        A layer slicer object controlling the creation of a slice
    """

    # Using frozen=True means these attributes aren't settable and don't
    # have an event emitter associated with them
    canvas: Canvas = Field(default_factory=Canvas, frozen=True)
    scene: Scene = Field(default_factory=Scene, frozen=True)
    cursor: Cursor = Field(
        default_factory=Cursor, frozen=True, deprecated='TODO'
    )
    dims: Dims = Field(default_factory=Dims, frozen=True)
    layers: LayerList = Field(
        default_factory=LayerList, frozen=True
    )  # Need to create custom JSON encoder for layer!
    help: str = ''
    status: Union[str, Dict[str, str]] = 'Ready'
    tooltip: Tooltip = Field(default_factory=Tooltip, frozen=True)
    theme: str = Field(default_factory=_current_theme)
    title: str = 'napari'

    # Need to use default factory because slicer is not copyable which
    # is required for default values.
    _layer_slicer: _LayerSlicer = PrivateAttr(default_factory=_LayerSlicer)
    _layer_list_scroll_progress: float = 0
    # True if any layer had custom axis labels the last time layers changed
    _layers_had_custom_axis_labels: bool = PrivateAttr(default=False)
    # True while dims changes should not slice layers, see _defer_slicing
    _slicing_deferred: bool = PrivateAttr(default=False)
    __viewbox_to_world: Affine = PrivateAttr(default_factory=Affine)
    _needs_viewbox_to_world_update: bool = PrivateAttr(default=True)

    def __init__(
        self, title='napari', ndisplay=2, order=(), axis_labels=()
    ) -> None:
        # allow extra attributes during model initialization, useful for mixins
        self.model_config['extra'] = 'allow'
        super().__init__(
            title=title,
            dims={
                'ndim': max(2, len(axis_labels), ndisplay, len(order)),
                'axis_labels': axis_labels,
                'ndisplay': ndisplay,
                'order': order,
            },
        )
        self.model_config['extra'] = 'ignore'

        settings = get_settings()
        self.tooltip.visible = settings.appearance.layer_tooltip_visibility
        settings.appearance.events.layer_tooltip_visibility.connect(
            self._tooltip_visible_update
        )

        self._update_camera_orientation()
        settings.application.events.depth_axis_orientation.connect(
            self._update_camera_orientation
        )
        settings.application.events.vertical_axis_orientation.connect(
            self._update_camera_orientation
        )
        settings.application.events.horizontal_axis_orientation.connect(
            self._update_camera_orientation
        )
        self._update_synced_camera()
        settings.application.events.synced_camera.connect(
            self._update_synced_camera
        )

        settings.experimental.events.async_.connect(self._update_async)

        # Add extra reset_view event. Ideally this should be removed in the
        # future.
        self.events.add(reset_view=Event)

        # Connect events
        self.dims.events.ndisplay.connect(self._update_layers)
        self.dims.events.ndisplay.connect(
            self._save_camera_state, position='first'
        )
        self.dims.events.ndisplay.connect(self._on_ndisplay_changed)
        self.dims.events.order.connect(self._update_layers)
        self.dims.events.order.connect(self.fit_to_view)
        self.dims.events.point.connect(self._update_layers)

        # Track previous ndisplay for per-mode camera state caching.
        self._previous_ndisplay: int = self.dims.ndisplay

        self.dims.events.margin_left.connect(self._update_layers)
        self.dims.events.margin_right.connect(self._update_layers)
        self.layers.events.inserted.connect(self._on_add_layer)
        self.layers.events.removed.connect(self._on_remove_layer)
        self.layers.events.reordered.connect(self._on_layers_change)
        self.layers.selection.events.active.connect(self._on_active_layer)
        self.layers.events.units.connect(self._on_layers_change)

        # Add mouse callback
        self.mouse_move_callbacks.append(update_status_from_cursor)
        self.mouse_move_callbacks.append(update_crosshair_position)
        self.mouse_wheel_callbacks.append(dims_scroll)
        self.mouse_wheel_callbacks.append(layers_scroll)
        self.mouse_double_click_callbacks.append(double_click_to_zoom)
        self.mouse_drag_callbacks.append(drag_to_zoom)

        self.events.theme.connect(self.canvas._update_bgcolor_from_viewer)

        # initialize the affine
        self._update_viewbox_to_world()

        self.scene.camera.events.center.connect(
            self._update_viewbox_to_world_deferred
        )
        self.scene.camera.events.zoom.connect(
            self._update_viewbox_to_world_deferred
        )
        self.scene.camera.events.angles.connect(
            self._update_viewbox_to_world_deferred
        )
        self.scene.camera.events.orientation.connect(
            self._update_viewbox_to_world_deferred
        )
        self.canvas.events.size.connect(self._update_viewbox_to_world_deferred)
        self.canvas.grid.events.connect(self._update_viewbox_to_world_deferred)
        self.dims.events.ndisplay.connect(
            self._update_viewbox_to_world_deferred
        )
        self.layers.events.inserted.connect(
            self._update_viewbox_to_world_deferred
        )
        self.layers.events.removed.connect(
            self._update_viewbox_to_world_deferred
        )
        self.layers.events.reordered.connect(
            self._update_viewbox_to_world_deferred
        )

    # simple properties exposing overlays for backward compatibility and easy access
    # NOTE: the type ignore comments are needed because the EventedDictNamespace does not
    #       know that specific elements match specific types
    @property
    @deprecated(
        (
            'viewer.camera is a deprecated attribute since 0.9.0. Use viewer.scene.camera instead.'
            ' There is currently no planned date for removal of the legacy attribute.'
        ),
        stacklevel=2,
    )
    def camera(self) -> Camera:
        """The camera model controlling the view of the scene.

        .. deprecated:: 0.9.0
            The camera property is deprecated. Use `viewer.scene.camera` instead.
        """
        return self.scene.camera

    @property
    @deprecated(
        (
            'viewer.axes is a deprecated attribute since 0.9.0. Use viewer.scene.overlays.axes instead.'
            ' There is currently no planned date for removal of the legacy attribute.'
        ),
        stacklevel=2,
    )
    def axes(self) -> SceneAxesOverlay:
        """The overlay controlling the display of the scene axes.

        .. deprecated:: 0.9.0
            The axes property is deprecated. Use `viewer.scene.overlays.axes` instead.
        """
        return self.scene.overlays.axes  # pyrefly: ignore [bad-return]

    @property
    @deprecated(
        (
            'viewer.floating_axes is a deprecated attribute since 0.9.0. Use viewer.canvas.overlays.axes instead.'
            ' There is currently no planned date for removal of the legacy attribute.'
        ),
        stacklevel=2,
    )
    def floating_axes(self) -> CanvasAxesOverlay:
        """The overlay controlling the display of the canvas axes.

        .. deprecated:: 0.9.0
            The floating_axes property is deprecated. Use `viewer.canvas.overlays.axes` instead.
        """
        return self.canvas.overlays.axes  # pyrefly: ignore [bad-return]

    @property
    @deprecated(
        (
            'viewer.scale_bar is a deprecated attribute since 0.9.0. Use viewer.canvas.overlays.scale_bar instead.'
            ' There is currently no planned date for removal of the legacy attribute.'
        ),
        stacklevel=2,
    )
    def scale_bar(self) -> ScaleBarOverlay:
        """The overlay controlling the display of the scale bar.

        .. deprecated:: 0.9.0
            The scale_bar property is deprecated. Use `viewer.canvas.overlays.scale_bar` instead.
        """
        return self.canvas.overlays.scale_bar  # pyrefly: ignore [bad-return]

    @property
    @deprecated(
        (
            'viewer.text_overlay is a deprecated attribute since 0.9.0. Use viewer.canvas.overlays.text instead.'
            ' There is currently no planned date for removal of the legacy attribute.'
        ),
        stacklevel=2,
    )
    def text_overlay(self) -> TextOverlay:
        """The overlay controlling the display of text on the canvas.

        .. deprecated:: 0.9.0
            The text_overlay property is deprecated. Use `viewer.canvas.overlays.text` instead.
        """
        return self.canvas.overlays.text  # pyrefly: ignore [bad-return]

    @property
    @deprecated(
        (
            'viewer.grid is a deprecated attribute since 0.9.0. Use viewer.canvas.grid instead.'
            ' There is currently no planned date for removal of the legacy attribute.'
        ),
        stacklevel=2,
    )
    def grid(self) -> GridCanvas:
        """The model controlling the display of the grid mode.

        .. deprecated:: 0.9.0
            The grid property is deprecated. Use `viewer.canvas.grid` instead.
        """
        return self.canvas.grid

    @property
    @deprecated(
        (
            'viewer.mouse_over_canvas is a deprecated attribute since 0.11.0. '
            'There is no planned replacement.'
        ),
        category=FutureWarning,
        stacklevel=2,
    )
    def mouse_over_canvas(self) -> bool:
        """Whether the mouse is over the canvas.

        .. deprecated:: 0.11.0
        """
        window = getattr(self, 'window', None)
        if window is None:
            return False
        return not window._qt_window._status_locked

    @mouse_over_canvas.setter
    @deprecated(
        (
            'viewer.mouse_over_canvas is a deprecated attribute since 0.11.0. '
            'This has no effect, and there is no planned replacement.'
        ),
        category=FutureWarning,
        stacklevel=2,
    )
    def mouse_over_canvas(self, value: bool) -> None:
        """Whether the mouse is over the canvas.

        .. deprecated:: 0.11.0
        """
        return

    def _tooltip_visible_update(self, event):
        self.tooltip.visible = event.value

    def _update_camera_orientation(self):
        """Update camera orientation based on settings."""
        settings = get_settings()

        self.scene.camera.orientation = (
            settings.application.depth_axis_orientation,
            settings.application.vertical_axis_orientation,
            settings.application.horizontal_axis_orientation,
        )

    def _update_synced_camera(self):
        """Update camera synced mode based on settings."""
        settings = get_settings()
        self.scene.camera.synced = settings.application.synced_camera

    @field_validator('theme')
    @classmethod
    def _valid_theme(cls, v):
        if not is_theme_available(v):
            raise ValueError(
                f"Theme '{v}' not found; options are {', '.join(available_themes())}."
            )

        return v

    def json(self, **kwargs):
        """Serialize to json."""
        # Manually exclude the layer list and active layer which cannot be serialized at this point
        # and mouse and keybindings don't belong on model
        # https://github.com/samuelcolvin/pydantic/pull/2231
        # https://github.com/samuelcolvin/pydantic/issues/660#issuecomment-642211017
        exclude = kwargs.pop('exclude', set())
        exclude = exclude.union(EXCLUDE_JSON)
        return super().model_dump_json(exclude=exclude, **kwargs)

    def model_dump(self, **kwargs) -> dict[str, Any]:
        """Convert to a dictionary."""
        # Manually exclude the layer list and active layer which cannot be serialized at this point
        # and mouse and keybindings don't belong on model
        # https://github.com/samuelcolvin/pydantic/pull/2231
        # https://github.com/samuelcolvin/pydantic/issues/660#issuecomment-642211017
        exclude = kwargs.pop('exclude', set())
        exclude = exclude.union(EXCLUDE_DICT)
        return super().model_dump(exclude=exclude, **kwargs)

    def __hash__(self):
        return id(self)

    def __str__(self):
        """Simple string representation"""
        return f'napari.Viewer: {self.title}'

    def _sliced_extent_world_augmented(self, layers=None) -> np.ndarray:
        """Extent of layers in world coordinates after slicing.

        D is either 2 or 3 depending on if the displayed data is 2D or 3D.

        Returns
        -------
        sliced_extent_world : array, shape (2, D)
        """
        layers = LayerList(layers) if layers is not None else self.layers
        for layer in layers:
            if layer not in self.layers:
                raise ValueError(
                    f'layer "{layer.name}" is not part of this viewer.'
                )
        if len(layers) == 0:
            # if no layers are present, assume image-like
            # with dimensions of size 512
            return np.vstack(
                [np.full(self.dims.ndim, -0.5), np.full(self.dims.ndim, 511.5)]
            )
        return layers._extent_world_augmented[:, self.dims.displayed]

    def reset_view(
        self,
        *,
        layers: Sequence[Layer] | None = None,
        margin: float = 0.05,
        reset_camera_angle: bool = True,
    ) -> None:
        """Reset the camera and fit the current layers to the canvas.

        Resets the angles of the camera, adjust the camera zoom,
        and centers the view so that all layers (or the given ones) are visible,
        accounting for the current grid mode and margin.

        Parameters
        ----------
        layers : sequence of Layer, optional
            If given, only consider the extent of the given layers when
            resetting the view. Otherwise, all layers in viewer.layers are
            used.
        margin : float in [0, 1)
            Margin as fraction of the canvas, showing blank space around the
            data. Default is 0.05 (5% of the canvas).
        reset_camera_angle : bool
            Whether to reset the camera angles to (0, 0, 0) before fitting
            to view. Default is True.
        """
        if self.dims.ndisplay == 3 and reset_camera_angle:
            self.scene.camera.angles = (0, 0, 0)
        self.fit_to_view(layers=layers, margin=margin)

    def fit_to_view(
        self, *, layers: Sequence[Layer] | None = None, margin: float = 0.05
    ) -> None:
        """Fit the layers content to the whole canvas.

        Adjusts the camera zoom and centers the view so that all visible layers
        (or the given ones) are within the canvas.

        Parameters
        ----------
        layers : sequence of Layer, optional
            If given, only consider the extent of the given layers when
            fitting to the view. Otherwise, all layers in viewer.layers are
            used.
        margin : float in [0, 1)
            Margin as fraction of the canvas, showing blank space around the
            data. Default is 0.05 (5% of the canvas).
        """
        # Get the scene parameters
        extent, scene_size, corner = self._get_scene_parameters(layers=layers)

        self.scene.camera.center = self._calculate_view_center(
            corner, scene_size
        )

        scale_factor = self._get_scale_factor(margin)

        # Set camera zoom based on ndisplay
        # zoom is defined as the number of canvas pixels per world pixel
        # The default value used below will zoom such that the whole field
        # of view will occupy 95% of the canvas on the most filled axis
        if np.max(scene_size) == 0:
            # TODO: does this even ever happen?
            self.scene.camera.zoom = scale_factor * np.min(self.canvas.size)

        elif self.dims.ndisplay == 2:
            self.scene.camera.zoom = self._get_2d_camera_zoom(
                scene_size, scale_factor
            )

        elif self.dims.ndisplay == 3:
            self.scene.camera.zoom = self._get_3d_camera_zoom(
                extent, scale_factor
            )

        # Emit a reset view event, which is no longer used internally, but
        # which maybe useful for building on napari.
        self.events.reset_view(
            center=self.scene.camera.center,
            zoom=self.scene.camera.zoom,
            angles=self.scene.camera.angles,
        )

    def _save_camera_state(self) -> None:
        """Save camera state for the mode we're leaving (runs at 'first').

        Always caches the current camera state so that the "separate"
        (synced=False) mode can restore it when returning to this
        ndisplay mode. Caching is harmless in synced mode since
        ``_on_ndisplay_changed`` does not use the cached values there.
        """
        self.scene.camera._cache_state(self._previous_ndisplay)

    def _on_ndisplay_changed(self) -> None:
        """Handle ndisplay changes based on the current camera synced mode.

        * ``synced=True`` — center and zoom persist between modes.
          The depth (z) component is set from the dims slider on 2D→3D
          and the dims slider tracks the camera z on 3D→2D.
        * ``synced=False`` — each mode remembers its own center, zoom,
          and angles independently (per-mode caching).
        """
        if self.scene.camera.synced:
            center = list(self.scene.camera.center)
            if len(self.dims.order) >= 3:
                new_display_dim = self.dims.order[-3]
                if self.dims.ndisplay == 3:
                    center[0] = float(self.dims.point[new_display_dim])
                else:
                    self.dims.set_point(new_display_dim, center[0])
                    center[0] = 0.0
            elif self.dims.ndisplay == 2:
                center[0] = 0.0
            self.scene.camera.center = center[0], center[1], center[2]
            self._previous_ndisplay = self.dims.ndisplay
            return

        # Separate (synced=False) — per-mode caching
        new_mode = self.dims.ndisplay
        cached = self.scene.camera._pop_cached_state(new_mode)
        if cached is not None:
            self.scene.camera.center = cached.center
            self.scene.camera.zoom = cached.zoom
            self.scene.camera.angles = cached.angles
        else:
            # First time in this mode — use fit_to_view defaults
            self.fit_to_view()
            self.scene.camera._cache_state(new_mode)
        self._previous_ndisplay = new_mode

    def _get_scene_parameters(
        self,
        *,
        layers: Sequence[Layer] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Get the scene parameters for the current grid mode.

        Returns
        -------
        extent : array, shape (2, D)
            An array with the min/max coordinate values of the layers
            First row is min values, second row is max values.
        scene_size : array, shape (D,)
            Size of the bounding box containing all layers.
        corner : array, shape (D,)
            Minimum coordinate values of the bounding box (i.e. extent[0]).
        """
        extent = self._sliced_extent_world_augmented(layers=layers)
        scene_size = extent[1] - extent[0]
        corner = extent[0]

        return extent, scene_size, corner

    def _calculate_view_center(self, corner, scene_size):
        """Calculate the center of the view based on the scene size."""

        center_array = np.add(corner, np.divide(scene_size, 2))[
            -self.dims.ndisplay :
        ]
        center = cast(
            tuple[float, float, float] | tuple[float, float],
            tuple(
                [0.0] * (self.dims.ndisplay - len(center_array))
                + list(center_array)
            ),
        )
        assert len(center) in (2, 3)
        return center

    def _get_scale_factor(self, margin: float) -> float:
        """Get the scale factor for camera zoom with a valid margin."""
        if 0 <= margin < 1:
            return 1 - margin
        raise ValueError(
            f'margin must be between 0 and 1; got {margin} instead.'
        )

    def _get_2d_camera_zoom(
        self, scene_size: np.ndarray, scale_factor: float
    ) -> float:
        """Get the camera zoom for 2D view."""
        scale = np.array(scene_size[-2:])
        scale[np.isclose(scale, 0)] = 1
        return scale_factor * np.min(
            self.canvas.viewbox_size(self.layers) / scale
        )

    def _get_3d_camera_zoom(
        self, extent: np.ndarray, scale_factor: float
    ) -> float:
        """Calculate the zoom such that the minimum of the bounding box fits the canvas."""
        bounding_box = self._calculate_bounding_box(
            extent=extent,
            view_direction=self.scene.camera.view_direction,
            up_direction=self.scene.camera.up_direction,
        )
        return scale_factor * np.min(
            self.canvas.viewbox_size(self.layers) / bounding_box
        )

    @staticmethod
    def _calculate_bounding_box(
        extent: np.ndarray,
        view_direction: tuple[float, float, float],
        up_direction: tuple[float, float, float],
    ) -> np.ndarray:
        """Calculate the bounding box of the rotated extent.

        Parameters
        ----------
        extent : array, shape (2, D)
            An array with shape (2, D) where D is the number of dimensions.
            The min/max coordinate values of the layers in world coordinates.
            First row contains minimum values, second row contains maximum
            values.
        view_direction : 3-tuple of float
            3D view direction vector of the camera.
        up_direction : 3-tuple of float
            3D direction vector pointing up on the canvas.

        Returns
        -------
        bounding_box : array, shape (2,)
            The bounding box of the rotated extent.
        """
        # calculate the difference between the min and max values of the extent
        # to know the size, and then squeeze the (1,D) array to (D) as
        # required for dot product
        size = np.squeeze(np.diff(extent, axis=0))

        # if the size vector is (2,) and the camera vector is (3,)
        # add a very small thickness to the size vector in the Z position
        # to make sure the cross product is valid, and no division by zero
        if len(size) < len(view_direction):
            size = np.insert(size, 0, 1e-10)

        # get the "rightward" direction that is perpendicular to the view and up directions
        right_direction = np.cross(view_direction, up_direction)

        # project the size vector onto the up and right directions to get the
        # displayed height and width.
        # size = [Z Y X] ; direction = [a b c]
        # size · direction =  Za + Yb + Xc = distance of size vector in given direction
        displayed_height = np.dot(np.abs(up_direction), size)
        displayed_width = np.dot(np.abs(right_direction), size)

        return np.array([displayed_height, displayed_width])

    def _new_labels(self) -> None:
        """Create new labels layer filling full world coordinates space."""
        if isinstance(
            base_layer := self.layers.selection.active, ScalarFieldBase
        ):
            layer = Labels(
                data=np.zeros(
                    base_layer.data.shape[
                        : base_layer.ndim
                    ],  # use :base_layer.ndim to cut channels from rgb images
                    dtype=get_settings().application.new_labels_dtype,
                ),
                scale=base_layer.scale,
                translate=base_layer.translate,
                rotate=base_layer.rotate,
                shear=base_layer.shear,
                units=base_layer.units,
                axis_labels=base_layer.axis_labels,
                affine=base_layer.affine,
                name=base_layer.name + ' - Labels',
            )
        elif self.layers.selection:
            # non scalar field layer or more than one layer selected
            layers_extent = self.layers.get_extent(self.layers.selection)
            extent = layers_extent.world
            scale = layers_extent.step
            units = layers_extent.units
            scene_size = extent[1] - extent[0]
            corner = extent[0]
            shape = [
                np.round(s / sc).astype('int') + 1
                for s, sc in zip(scene_size, scale, strict=False)
            ]
            dtype_str = get_settings().application.new_labels_dtype
            empty_labels = np.zeros(shape, dtype=dtype_str)
            active = self.layers.selection.active
            axis_labels = active.axis_labels if active is not None else None
            layer = Labels(
                data=empty_labels,
                translate=np.array(corner),
                scale=scale,
                units=units,
                axis_labels=axis_labels,
            )
        else:
            layer = Labels(
                data=np.zeros(
                    (512, 512),
                    dtype=get_settings().application.new_labels_dtype,
                )
            )
        self.add_layer(layer)

    def _on_layer_reload(self, event: Event) -> None:
        self.dims.units = self.layers.extent.units
        self._layer_slicer.submit(
            layers=[event.layer], dims=self.dims, force=True
        )

    @contextmanager
    def _defer_slicing(self) -> Generator[None, None, None]:
        """Prevent dims changes from slicing layers.

        The caller is responsible for slicing afterwards.
        """
        previous = self._slicing_deferred
        self._slicing_deferred = True
        try:
            yield
        finally:
            self._slicing_deferred = previous

    def _update_layers(self, *, layers=None):
        """Updates the contained layers.

        Parameters
        ----------
        layers : list of napari.layers.Layer, optional
            List of layers to update. If none provided updates all.
        """
        if self._slicing_deferred:
            return
        layers = layers or self.layers
        self.dims.units = self.layers.extent.units
        self._layer_slicer.submit(layers=layers, dims=self.dims)

    def _on_active_layer(self, event):
        """Update viewer state for a new active layer."""
        active_layer = event.value
        if active_layer is None:
            for layer in self.layers:
                layer.update_transform_box_visibility(False)
                layer.update_highlight_visibility(False)
            self.help = ''
            self.scene.camera.mouse_pan = True
            self.scene.camera.mouse_zoom = True
        else:
            active_layer.update_transform_box_visibility(True)
            active_layer.update_highlight_visibility(True)
            for layer in self.layers:
                if layer != active_layer:
                    layer.update_transform_box_visibility(False)
                    layer.update_highlight_visibility(False)
            self.help = active_layer.help
            self.scene.camera.mouse_pan = active_layer.mouse_pan
            self.scene.camera.mouse_zoom = active_layer.mouse_zoom

    def _merge_dims_and_layers_axis_labels(self) -> tuple[str, ...]:
        """Combine layerlist axis labels onto the current dims labels.

        Replaces dims axis label at indices where layers axis labels exist.
        """
        updated_axis_labels = list(self.dims.axis_labels)
        for pos, label in enumerate(self.layers.axis_labels):
            if label != str(pos - self.dims.ndim):
                updated_axis_labels[pos] = label
        return tuple(updated_axis_labels)

    def _on_layers_change(self):
        if len(self.layers) == 0:
            self.dims.ndim = 2
            self.dims.reset()
            self._layers_had_custom_axis_labels = False
        else:
            ranges = self.layers._ranges
            # TODO: can be optimized with dims.update(), but events need fixing
            self.dims.ndim = len(ranges)
            self.dims.range = ranges
            self.dims.units = self.layers.units
            layers_are_default = all(
                layer._has_default_axis_labels() for layer in self.layers
            )
            if self._layers_had_custom_axis_labels and layers_are_default:
                # All layers are back to default, so reset the stale dims labels
                self.dims.axis_labels = self.layers.axis_labels
            else:
                self.dims.axis_labels = (
                    self._merge_dims_and_layers_axis_labels()
                )
            self._layers_had_custom_axis_labels = not layers_are_default

    def _update_mouse_pan(self, event):
        """Set the viewer interactive mouse panning"""
        if event.source is self.layers.selection.active:
            self.scene.camera.mouse_pan = event.mouse_pan

    def _update_mouse_zoom(self, event):
        """Set the viewer interactive mouse zoom"""
        if event.source is self.layers.selection.active:
            self.scene.camera.mouse_zoom = event.mouse_zoom

    def _update_async(self, event: Event) -> None:
        """Set layer slicer to force synchronous if async is disabled."""
        self._layer_slicer._force_sync = not event.value

    def _calc_status_from_cursor(
        self,
        world_position: tuple[float, ...],
        view_direction: np.ndarray[tuple[Literal[3]], np.dtype[np.floating]]
        | None,
        canvas_position: tuple[int, int],
        viewbox: tuple[int, int],
    ) -> tuple[str | dict, str]:
        """Calculate coordinates and status info from cursor position.

        General logic:
        - restrict info to only layers inside the hovered grid viewbox
        - restrict info to only selected layers, if any
        - if only one is shown, show more detailed info
        """
        if view_direction is None:
            viewbox_size = self.canvas.viewbox_size(self.layers)
            viewbox_position = tuple(np.array(canvas_position) % viewbox_size)
            view_direction = self.scene.camera.calculate_nd_view_direction(
                ndim=self.dims.ndim,
                dims_displayed=self.dims.displayed,
                canvas_position=viewbox_position,
                canvas_size=viewbox_size,
            )

        selection = self.layers.selection
        valid_layers: Sequence[Layer]
        layers_in_viewbox: list[Layer] = [
            self.layers[idx]
            for idx in sorted(
                self.canvas.grid.contents_at(viewbox, self.layers),
                reverse=self.canvas.grid.stride > 0,
            )
        ]
        valid_layers = [
            layer
            for layer in layers_in_viewbox
            if (not selection or layer in selection)
            and layer._slicing_state._loaded
        ]

        # if showing status for a single layer, we give more info (old version)
        # and set the tooltip text
        if len(valid_layers) == 1:
            if self.tooltip.visible:
                tooltip_text = valid_layers[0]._get_tooltip_text(
                    np.asarray(world_position),
                    view_direction=view_direction,
                    dims_displayed=list(self.dims.displayed),
                    world=True,
                )
            else:
                tooltip_text = ''

            status = valid_layers[0].get_status(
                world_position,
                view_direction=view_direction,
                dims_displayed=list(self.dims.displayed),
                world=True,
            )

            if status['value'] == '':
                # 'coordinates' is the one used by the status bar itself
                status['coordinates'] = f'{status["coords"]}: [empty]'
            return status, tooltip_text

        # for multiple layers, combine the statuses
        statuses: list[str] = []
        coords = ''
        for layer in valid_layers:
            status = layer.get_status(
                world_position,
                view_direction=view_direction,
                dims_displayed=list(self.dims.displayed),
                world=True,
            )
            if not coords or not layer._use_integer_coords_in_status():
                # we prioritize float coords if any layer wants them
                coords = status['coords']
            if status['value']:
                statuses.append(f'{layer.name}: {status["value"]}')

        separator = '    '
        values = '[empty]' if not statuses else separator.join(statuses)

        status_str = f'{coords} » {values}'
        return status_str, ''

    @deprecated(
        'update_status_from_cursor will be removed. Use a mouse callback isntead.'
    )
    def update_status_from_cursor(self):
        """Update the status and tooltip from the cursor position.

        .. deprecated: 0.11.0:
            update_status_from_cursor will be removed; use a mouse callback instead.
        """
        # TODO: will remove this so we don't use the internal self.cursor, but for now deprecate
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', FutureWarning)
            self.status, self.tooltip.text = self._calc_status_from_cursor(
                self.cursor.position,
                self.cursor._view_direction,
                (0, 0),
                self.cursor.viewbox or (0, 0),
            )
        if (active := self.layers.selection.active) is not None:
            self.help = active.help

    def _viewbox_origin(self, viewbox: tuple[int, int] = (0, 0)) -> np.ndarray:
        """Origin of a grid viewbox in global canvas pixels.

        Parameters
        ----------
        viewbox : tuple of int
            (row, col) coordinates of the grid viewbox.

        Returns
        -------
        np.ndarray
            (y, x) offset of the top-left corner of the viewbox, including
            grid spacing. Zero when the grid is disabled.
        """
        if not self.canvas.grid.enabled:
            return np.zeros(2)
        viewbox_size = np.array(
            self.canvas.viewbox_size(self.layers), dtype=float
        )
        spacing = float(
            self.canvas.grid._compute_canvas_spacing(
                self.canvas.size, self.layers
            )
        )
        step = viewbox_size + spacing
        return step * np.asarray(viewbox, dtype=float)

    def canvas_to_viewbox(
        self,
        canvas_position: np.ndarray | tuple[int, int],
        viewbox: tuple[int, int] = (0, 0),
    ) -> np.ndarray:
        """Convert global canvas pixels to viewbox-local pixels.

        Parameters
        ----------
        canvas_position : tuple or array
            (y, x) position in global canvas pixels. A batch of shape
            ``(n_points, 2)`` is also accepted.
        viewbox : tuple of int
            (row, col) coordinates of the grid viewbox.

        Returns
        -------
        np.ndarray
            (y, x) position relative to the top-left corner of the viewbox.
        """
        return np.asarray(canvas_position, dtype=float) - self._viewbox_origin(
            viewbox
        )

    def viewbox_to_canvas(
        self,
        viewbox_position: np.ndarray | tuple[int, int],
        viewbox: tuple[int, int] = (0, 0),
    ) -> np.ndarray:
        """Convert viewbox-local pixels to global canvas pixels.

        Inverse of :meth:`canvas_to_viewbox`.

        Parameters
        ----------
        viewbox_position : tuple or array
            (y, x) position relative to the top-left corner of the viewbox.
            A batch of shape ``(n_points, 2)`` is also accepted.
        viewbox : tuple of int
            (row, col) coordinates of the grid viewbox.

        Returns
        -------
        np.ndarray
            (y, x) position in global canvas pixels.
        """
        return np.asarray(
            viewbox_position, dtype=float
        ) + self._viewbox_origin(viewbox)

    @property
    def _viewbox_to_world(self) -> Affine:
        """Viewbox to world affine transform.

        This affine describe the non-projective component of the transform
        between a viewbox's scene and the global world coordinates.

        The projective component is handled by canvas_to_world separately,
        since it's not reversible and requires custom handling in the two
        directions.
        """
        if self._needs_viewbox_to_world_update:
            # deferred calculation to only when needed
            self._update_viewbox_to_world()
        return self.__viewbox_to_world

    def _update_viewbox_to_world_deferred(self, event=None) -> None:
        """Defer recomputation of the persistent viewbox -> world affine."""
        self._needs_viewbox_to_world_update = True

    def _update_viewbox_to_world(self) -> None:
        """Update the persisstent viewbox -> world affine."""
        from scipy.spatial.transform import Rotation as R

        ndisplay = self.dims.ndisplay
        zoom = float(self.scene.camera.zoom)
        viewbox_size = np.array(
            self.canvas.viewbox_size(self.layers), dtype=float
        )
        half = viewbox_size / 2

        # Orientation flips. Only x and y matter, not z, because in 3D we
        # project onto the camera-center plane.
        vertical, horizontal = self.scene.camera.orientation2d
        flip_map = np.diag(
            [
                1,
                -1 if vertical == VerticalAxisOrientation.UP else 1,
                -1 if horizontal == HorizontalAxisOrientation.LEFT else 1,
            ]
        )

        if ndisplay == 2:
            center = np.asarray(self.scene.camera.center[1:], dtype=float)
            linear_matrix = flip_map[1:, 1:] / zoom
            translate = center - linear_matrix @ half
        else:
            # note that while we call napari axes "zyx", in terms of angles to
            # rot conversion we need to treat them as normal xyz for internal
            # consistency (zyx actually describes a different rotation order)
            rot_matrix = R.from_euler(
                'xyz',
                np.asarray(self.scene.camera.angles, dtype=float),
                degrees=True,
            ).as_matrix()
            center = np.asarray(
                self.scene.camera.center[-ndisplay:], dtype=float
            )
            linear_matrix = (rot_matrix.T / zoom) @ flip_map
            translate = center - linear_matrix @ np.array([0.0, *half])

        # get the Affine object, which is our own fancy transform machinery
        affine = self.__viewbox_to_world
        if affine.ndim != ndisplay:
            affine_matrix = np.eye(ndisplay + 1)
            affine_matrix[:-1, :-1] = linear_matrix
            affine_matrix[:-1, -1] = translate
            self.__viewbox_to_world = Affine(affine_matrix=affine_matrix)
        else:
            affine.linear_matrix = linear_matrix
            affine.translate = translate

        affine.name = 'viewbox_to_world'

        self._needs_viewbox_to_world_update = False

    def canvas_to_world(
        self,
        canvas_position: tuple[int, int],
        viewbox: tuple[int, int] = (0, 0),
    ) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
        """Convert canvas pixel position to world coordinates.

        The position is calculated on a plane parallel to the screen and passing
        through the camera center, so it is unaffected by perspective.

        Parameters
        ----------
        canvas_position : tuple of int
            (y, x) position in canvas pixels.
        viewbox : tuple of int
            (row, col) coordinates of the grid viewbox relative to which
            to calculate the transformation.

        Returns
        -------
        world_position : np.ndarray
            Canvas position (on the canvas plane) converted to world coordinates.
        """
        viewbox_position = self.canvas_to_viewbox(canvas_position, viewbox)
        if self.dims.ndisplay == 2:
            world_displayed = self._viewbox_to_world(viewbox_position)
        else:
            # the depth is set to zero because we want the position at the
            # plane of the camera center.
            # Any modifications should be done by callers afterwards.
            viewbox_position_3d = np.array([0.0, *viewbox_position])
            world_displayed = self._viewbox_to_world(viewbox_position_3d)

        # with fewer dims than ndisplay , the leading components
        # have no dim to map onto, so we drop them
        displayed = self.dims.displayed
        world_displayed = world_displayed[-len(displayed) :]

        # embed it in the world point
        position_world = list(self.dims.point)
        for i, d in enumerate(displayed):
            position_world[d] = world_displayed[i]
        return np.array(position_world)

    def world_to_canvas(
        self,
        world_positions: np.ndarray,
        viewbox: tuple[int, int] = (0, 0),
    ) -> np.ndarray:
        """Convert world coordinates to canvas pixel position.

        Inverse of canvas_to_world. Coordinates behind the camera return
        NaN.

        Parameters
        ----------
        world_positions : array
            Full nD world coordinates, shape ``(ndim,)`` for a single
            point or ``(n_points, ndim)`` for a batch. Non-displayed
            dims are ignored.
        viewbox : tuple of int
            (row, col) coordinates of the grid viewbox relative to which
            to calculate the transformation.

        Returns
        -------
        canvas_position : np.ndarray
            (y, x) position in canvas pixels (NaN if behind the camera).
            Shape ``(2,)`` for a single point, ``(n_points, 2)`` for a batch.
        """

        world_positions = np.asarray(world_positions, dtype=float)

        ndisplay = self.dims.ndisplay
        camera = self.scene.camera

        viewbox_size = np.array(self.canvas.viewbox_size(self.layers))
        # TODO: account for thick slicing somehow?
        world_displayed = world_positions[..., list(self.dims.displayed)]
        viewbox_coords = self._viewbox_to_world.inverse(world_displayed)

        if ndisplay == 2:
            return self.viewbox_to_canvas(viewbox_coords, viewbox)

        # 3D: inverse-affine viewbox position, plus perspective divide
        depth = viewbox_coords[..., 0] / float(camera.zoom)
        ortho = viewbox_coords[..., 1:]
        viewbox_center = viewbox_size / 2

        if camera.perspective == 0:
            return self.viewbox_to_canvas(ortho, viewbox)

        h = float(viewbox_size[0])
        dist_world = (h / camera.zoom) / (
            2 * np.tan(np.radians(max(float(camera.perspective), 0.01)) / 2)
        )
        denom = dist_world - depth
        valid = np.asarray(denom > 0)
        factor = np.full(np.shape(denom), np.nan, dtype=float)
        np.divide(
            dist_world,
            denom,
            out=factor,
            where=valid,
        )

        return self.viewbox_to_canvas(
            viewbox_center + (ortho - viewbox_center) * factor[..., None],
            viewbox,
        )

    def get_layer_values(
        self,
        canvas_position: tuple[int, int],
        view_direction: npt.ArrayLike | None = None,
        layers: Iterable[Layer] | None = None,
    ) -> list[tuple[Layer, Any, np.ndarray]]:
        """Get all layer values at canvas position, sorted by distance from camera.

        If no position is provided, uses the values of cursor.canvas_position and
        cursor._view_direction. If a position is provided, uses camera.view_direction
        (orthographic) unless a view direction is provided as well.

        Parameters
        ----------
        canvas_position : tuple of int, optional
            (x, y) position in canvas pixels.
        view_direction : np.ndarray, optional
            View direction at the canvas position.

        Returns
        ------
        hits : list[tuple[Layer, Any, np.ndarray]]
            list of (layer, value, world position), sorted by distance
            from camera (closest first).
        """
        if view_direction is None:
            view_direction = self.scene.camera.view_direction

        if layers is None:
            layers = self.layers
        elif not all(layer in self.layers for layer in layers):
            raise ValueError(
                'can only get values of layers that are in this viewer'
            )

        # loop layers front to back: in case of identical hit depths,
        # the frontmost is prioritized (as in 2D)
        layers = sorted(
            layers, key=lambda layer: self.layers.index(layer), reverse=True
        )

        world_position = self.canvas_to_world(canvas_position)

        hits = []
        for layer in layers[::-1]:
            if not layer.visible or layer.opacity == 0:
                # TODO: is this ok? this is how it works elsewhere...
                continue

            for value, hit_position in layer.iter_values_along_ray(
                world_position,
                view_direction=view_direction,
                dims_displayed=list(self.dims.displayed),
                world=True,
            ):
                distance = np.linalg.norm(
                    np.asarray(hit_position) - world_position
                )
                hits.append((layer, value, hit_position, distance))

        # sort by distance from the camera and discard that
        hits.sort(key=lambda x: x[3])
        return [(layer, value, pos) for layer, value, pos, _ in hits]

    @property
    def experimental(self):
        """Experimental commands for IPython console.

        For example run "viewer.experimental.cmds.loader.help".
        """
        from napari.components.experimental.commands import (
            ExperimentalNamespace,
        )

        return ExperimentalNamespace(self.layers)

    def _on_add_layer(self, event):
        """Connect new layer events.

        Parameters
        ----------
        event : :class:`napari.layers.Layer`
            Layer to add.
        """
        layer = event.value

        # Connect individual layer events to viewer events
        # TODO: in a future PR, we should now be able to connect viewer *only*
        # to viewer.layers.events... and avoid direct viewer->layer connections
        layer.events.mouse_pan.connect(self._update_mouse_pan)
        layer.events.mouse_zoom.connect(self._update_mouse_zoom)
        layer.events.data.connect(self._on_layers_change)
        layer.events.scale.connect(self._on_layers_change)
        layer.events.units.connect(self._on_layers_change)
        layer.events.translate.connect(self._on_layers_change)
        layer.events.rotate.connect(self._on_layers_change)
        layer.events.shear.connect(self._on_layers_change)
        layer.events.affine.connect(self._on_layers_change)
        layer.events.axis_labels.connect(self._on_layers_change)
        layer.events.name.connect(self.layers._update_name)
        layer.events.reload.connect(self._on_layer_reload)
        if hasattr(layer.events, 'mode'):
            layer.events.mode.connect(self._on_layer_mode_change)
        layer.events.visible.connect(self._update_viewbox_to_world_deferred)
        self._layer_help_from_mode(layer)

        # For the first layer, set the dims to the middle
        first_layer_being_added = len(self.layers) == 1
        if first_layer_being_added:
            with self._defer_slicing():
                # Update dims
                self._on_layers_change()
                self.dims._go_to_center_step()
        else:
            self._on_layers_change()
        # Slice current layer based on dims
        self._update_layers(layers=[layer])

        if first_layer_being_added:
            self.reset_view()

    @staticmethod
    def _layer_help_from_mode(layer: Layer):
        """
        Update layer help text base on layer mode.
        """
        layer_to_func_and_mode: dict[type[Layer], list] = {
            Points: points_fun_to_mode,
            Labels: labels_fun_to_mode,
            Shapes: shapes_fun_to_mode,
            Vectors: vectors_fun_to_mode,
            Image: image_fun_to_mode,
            Surface: surface_fun_to_mode,
            Tracks: tracks_fun_to_mode,
        }

        help_li = []
        shortcuts = get_settings().shortcuts.shortcuts

        for fun, mode_ in layer_to_func_and_mode.get(layer.__class__, []):
            if mode_ == layer.mode:
                continue
            action_name = f'napari:{fun.__name__}'
            desc = action_manager._actions[action_name].description.lower()
            if not shortcuts.get(action_name, []):
                continue
            help_li.append(f'use <{shortcuts[action_name][0]}> for {desc}')

        layer.help = ', '.join(help_li)

    def _on_layer_mode_change(self, event):
        self._layer_help_from_mode(event.source)
        if (active := self.layers.selection.active) is not None:
            self.help = active.help

    def _on_remove_layer(self, event):
        """Disconnect old layer events.

        Parameters
        ----------
        event : napari.utils.event.Event
            Event which will remove a layer.

        Returns
        -------
        layer : :class:`napari.layers.Layer` or list
            The layer that was added (same as input).
        """
        layer = event.value

        # Disconnect all connections from layer
        disconnect_events(layer.events, self)
        disconnect_events(layer.events, self.layers)

        self._on_layers_change()

    def add_layer(self, layer: Layer) -> Layer:
        """Add a layer to the viewer.

        Parameters
        ----------
        layer : :class:`napari.layers.Layer`
            Layer to add.

        Returns
        -------
        layer : :class:`napari.layers.Layer` or list
            The layer that was added (same as input).
        """
        # Adding additional functionality inside `add_layer`
        # should be avoided to keep full functionality
        # from adding a layer through the `layers.append`
        # method
        self.layers.append(layer)
        return layer

    def add_image(
        self,
        data=None,
        *,
        channel_axis=None,
        affine=None,
        attenuation=0.05,
        auto_contrast=False,
        axis_labels=None,
        blending=None,
        cache=True,
        colormap=None,
        contrast_limits=None,
        custom_interpolation_kernel_2d=None,
        depiction='volume',
        experimental_clipping_planes=None,
        gamma=1.0,
        interpolation2d='nearest',
        interpolation3d='linear',
        iso_threshold=None,
        locked_data_level=None,
        metadata=None,
        multiscale=None,
        name=None,
        opacity=1.0,
        plane=None,
        projection_mode='mean',
        rendering='mip',
        rgb=None,
        rotate=None,
        scale=None,
        shear=None,
        translate=None,
        units=None,
        visible=True,
    ) -> Image | list[Image]:
        """Add one or more Image layers to the layer list.

        Parameters
        ----------
        data : array or list of array
            Image data. Can be N >= 2 dimensional. If the last dimension has length
            3 or 4 can be interpreted as RGB or RGBA if rgb is `True`. If a
            list and arrays are decreasing in shape then the data is treated as
            a multiscale image. Please note multiscale rendering is only
            supported in 2D. In 3D, only the lowest resolution scale is
            displayed.
        channel_axis : int, optional
            Axis to expand image along. If provided, each channel in the data
            will be added as an individual image layer. In channel_axis mode,
            other parameters MAY be provided as lists. The Nth value of the list
            will be applied to the Nth channel in the data. If a single value
            is provided, it will be broadcast to all Layers.
            All parameters except data, rgb, and multiscale can be provided as
            list of values. If a list is provided, it must be the same length as
            the axis that is being expanded as channels.
        affine : n-D array or napari.utils.transforms.Affine
            (N+1, N+1) affine transformation matrix in homogeneous coordinates.
            The first (N, N) entries correspond to a linear transform and
            the final column is a length N translation vector and a 1 or a
            napari `Affine` transform object. Applied as an extra transform on
            top of the provided scale, rotate, and shear values.
        attenuation : float or list of float
            Attenuation rate for attenuated maximum intensity projection.
        auto_contrast : bool
            Wether to automatically set contrast limits to the min and max of the
            currently viewed slice. If True, contrast limits will be updated
            whenever the slice changes.
        axis_labels : tuple of str
            Dimension names of the layer data.
            If not provided, axis_labels will be set to (..., '-2', '-1').
        blending : str or list of str
            One of a list of preset blending modes that determines how RGB and
            alpha values of the layer visual get mixed. Allowed values are
            {'translucent', 'translucent_no_depth', 'additive', 'minimum', 'opaque'}.
        cache : bool or list of bool
            Whether slices of out-of-core datasets should be cached upon
            retrieval. Currently, this only applies to dask arrays.
        colormap : str, napari.utils.Colormap, tuple, dict, list or list of these types
            Colormaps to use for luminance images. If a string, it can be the name
            of a supported colormap from vispy or matplotlib or the name of
            a vispy color or a hexadecimal RGB color representation.
            If a tuple, the first value must be a string to assign as a name to a
            colormap and the second item must be a Colormap. If a dict, the key must
            be a string to assign as a name to a colormap and the value must be a
            Colormap.
        contrast_limits : list (2,)
            Intensity value limits to be used for determining the minimum and maximum colormap bounds for
            luminance images. If not passed, they will be calculated as the min and max intensity value of
            the image.
        custom_interpolation_kernel_2d : np.ndarray
            Convolution kernel used with the 'custom' interpolation mode in 2D rendering.
        depiction : str or list of str
            3D Depiction mode. Must be one of {'volume', 'plane'}.
            The default value is 'volume'.
        experimental_clipping_planes : list of dicts, list of ClippingPlane, or ClippingPlaneList
            Each dict defines a clipping plane in 3D in data coordinates.
            Valid dictionary keys are {'position', 'normal', and 'enabled'}.
            Values on the negative side of the normal are discarded if the plane is enabled.
        gamma : float or list of float
            Gamma correction for determining colormap linearity; defaults to 1.
        interpolation2d : str or list of str
            Interpolation mode used by vispy for rendering 2d data.
            Must be one of our supported modes.
            (for list of supported modes see Interpolation enum)
            'custom' is a special mode for 2D interpolation in which a regular grid
            of samples is taken from the texture around a position using 'linear'
            interpolation before being multiplied with a custom interpolation kernel
            (provided with 'custom_interpolation_kernel_2d').
        interpolation3d : str or list of str
            Same as 'interpolation2d' but for 3D rendering.
        iso_threshold : float or list of float
            Threshold for isosurface.
        locked_data_level : int, optional
            Lock the multiscale resolution level to a specific index. When set,
            forces rendering at the given multiscale level instead of automatic
            level selection based on the viewport. Set to ``None`` (default) to
            use automatic selection.
        metadata : dict or list of dict
            Layer metadata.
        multiscale : bool
            Whether the data is a multiscale image or not. Multiscale data is
            represented by a list of array-like image data. If not specified by
            the user and if the data is a list of arrays that decrease in shape,
            then it will be taken to be multiscale. The first image in the list
            should be the largest. Please note multiscale rendering is only
            supported in 2D. In 3D, only the lowest resolution scale is
            displayed.
        name : str or list of str
            Name of the layer.
        opacity : float or list
            Opacity of the layer visual, between 0.0 and 1.0.
        plane : dict or SlicingPlane
            Properties defining plane rendering in 3D. Properties are defined in
            data coordinates. Valid dictionary keys are
            {'position', 'normal', 'thickness', and 'enabled'}.
        projection_mode : str
            How data outside the viewed dimensions, but inside the thick Dims slice will
            be projected onto the viewed dimensions. Must fit to cls._projectionclass
        rendering : str or list of str
            Rendering mode used by vispy. Must be one of our supported
            modes. If a list then must be same length as the axis that is being
            expanded as channels.
        rgb : bool, optional
            Whether the image is RGB or RGBA if rgb. If not
            specified by user, but the last dimension of the data has length 3 or 4,
            it will be set as `True`. If `False`, the image is interpreted as a
            luminance image.
        rotate : float, 3-tuple of float, n-D array or list.
            If a float, convert into a 2D rotation matrix using that value as an
            angle. If 3-tuple, convert into a 3D rotation matrix, using a yaw,
            pitch, roll convention. Otherwise, assume an nD rotation. Angles are
            assumed to be in degrees. They can be converted from radians with
            'np.degrees' if needed.
        scale : tuple of float or list of tuple of float
            Scale factors for the layer.
        shear : 1-D array or list.
            A vector of shear values for an upper triangular n-D shear matrix.
        translate : tuple of float or list of tuple of float
            Translation values for the layer.
        units : tuple of str or pint.Unit, optional
            Units of the layer data in world coordinates.
            If not provided, the default units are assumed to be pixels.
        visible : bool or list of bool
            Whether the layer visual is currently being displayed.

        Returns
        -------
        layer : :class:`napari.layers.Image` or list
            The newly-created image layer or list of image layers.
        """
        # A list of only None (e.g. [None, None]) means "no colormap specified"
        # for every channel, so treat it like a single None and use the
        # default colormaps instead of black ones. A tuple is not handled here,
        # because a tuple is used to create a single colormap.
        if (
            channel_axis is not None
            and isinstance(colormap, list)
            and len(colormap) > 0
            and all(cmap is None for cmap in colormap)
        ):
            colormap = None

        if colormap is not None:
            # standardize colormap argument(s) to Colormaps, and make sure they
            # are in AVAILABLE_COLORMAPS.  This will raise one of many various
            # errors if the colormap argument is invalid.  See
            # ensure_colormap for details
            if isinstance(colormap, list):
                colormap = [ensure_colormap(c) for c in colormap]
            else:
                colormap = ensure_colormap(colormap)

        # doing this here for IDE/console autocompletion in add_image function.
        kwargs = {
            'rgb': rgb,
            'axis_labels': axis_labels,
            'colormap': colormap,
            'contrast_limits': contrast_limits,
            'gamma': gamma,
            'locked_data_level': locked_data_level,
            'interpolation2d': interpolation2d,
            'interpolation3d': interpolation3d,
            'rendering': rendering,
            'depiction': depiction,
            'iso_threshold': iso_threshold,
            'attenuation': attenuation,
            'auto_contrast': auto_contrast,
            'name': name,
            'metadata': metadata,
            'scale': scale,
            'translate': translate,
            'rotate': rotate,
            'shear': shear,
            'affine': affine,
            'opacity': opacity,
            'blending': blending,
            'visible': visible,
            'multiscale': multiscale,
            'cache': cache,
            'plane': plane,
            'experimental_clipping_planes': experimental_clipping_planes,
            'custom_interpolation_kernel_2d': custom_interpolation_kernel_2d,
            'projection_mode': projection_mode,
            'units': units,
        }

        # these arguments are *already* iterables in the single-channel case.
        iterable_kwargs = {
            'scale',
            'translate',
            'rotate',
            'shear',
            'affine',
            'contrast_limits',
            'metadata',
            'experimental_clipping_planes',
            'custom_interpolation_kernel_2d',
            'axis_labels',
            'units',
        }

        if channel_axis is None:
            kwargs['colormap'] = kwargs['colormap'] or 'gray'
            kwargs['blending'] = kwargs['blending'] or 'translucent_no_depth'
            # Helpful message if someone tries to add multi-channel kwargs,
            # but forget the channel_axis arg
            for k, v in kwargs.items():
                if k not in iterable_kwargs and is_sequence(v):
                    raise TypeError(
                        f"Received sequence for argument '{k}', did you mean to specify a 'channel_axis'? "
                    )
            layer = Image(data, **kwargs)  # pyrefly: ignore [bad-argument-type]
            self.layers.append(layer)

            return layer

        layerdata_list = split_channels(data, channel_axis, **kwargs)  # pyrefly: ignore [bad-argument-type]

        layer_list = [
            Image(image, **i_kwargs) for image, i_kwargs, _ in layerdata_list
        ]
        self.layers.extend(layer_list)

        return layer_list

    def open_sample(
        self,
        plugin: str,
        sample: str,
        reader_plugin: str | None = None,
        **kwargs,
    ) -> list[Layer]:
        """Open `sample` from `plugin` and add it to the viewer.

        To see all available samples registered by plugins, use
        :func:`napari.plugins.available_samples`

        Parameters
        ----------
        plugin : str
            name of a plugin providing a sample
        sample : str
            name of the sample
        reader_plugin : str, optional
            reader plugin to use, passed to ``viewer.open``. Only used if the
            sample data is an URI (Uniform Resource Identifier). By default None.
        **kwargs
            additional kwargs will be passed to the sample data loader provided
            by `plugin`.  Use of ``**kwargs`` may raise an error if the kwargs do
            not match the sample data loader.

        Returns
        -------
        layers : list
            A list of any layers that were added to the viewer.

        Raises
        ------
        KeyError
            If `plugin` does not provide a sample named `sample`.
        """
        plugin_spec_reader = None
        data: SampleDataCreator | SampleData | None
        # try with npe2
        data, available = _npe2.get_sample_data(plugin, sample)

        # npe2 uri sample data, extract the path so we can use viewer.open
        if (
            data is not None
            and hasattr(data, '__self__')
            and hasattr(data.__self__, 'uri')
        ):
            if (
                hasattr(data.__self__, 'reader_plugin')
                and data.__self__.reader_plugin != reader_plugin
            ):
                # if the user chose a reader_plugin, we use their choice
                # but we remember what the plugin declared so we can inform the user if it fails
                plugin_spec_reader = data.__self__.reader_plugin
                reader_plugin = reader_plugin or plugin_spec_reader
            data = data.__self__.uri

        if data is None:
            msg = f'Plugin {plugin!r} does not provide sample data named {sample!r}. '
            if available:
                msg = f'Plugin {plugin!r} does not provide sample data named {sample!r}. Available samples include: {available}.'
            else:
                msg = f'Plugin {plugin!r} does not provide sample data named {sample!r}. No plugin samples have been registered.'

            raise KeyError(msg)

        with layer_source(sample=(plugin, sample)):
            if callable(data):
                added = []
                needs_error = True
                for datum in ensure_list_of_layer_data_tuple(
                    list(data(**kwargs))
                ):
                    if datum[0] is not None:
                        needs_error = False
                        added.extend(self._add_layer_from_data(*datum))
                if needs_error:
                    raise ValueError(
                        f'Sample "{sample}" from plugin "{plugin}" did not return any valid layer data tuples.'
                    )
                return added
            if isinstance(data, str | Path):
                try:
                    return self.open(data, plugin=reader_plugin)
                except Exception as e:
                    # user chose a different reader to the one specified by the plugin
                    # and it failed - let them know the plugin declared something else
                    if (
                        plugin_spec_reader is not None
                        and reader_plugin != plugin_spec_reader
                    ):
                        raise ValueError(
                            f'Chosen reader {reader_plugin} failed to open sample. Plugin {plugin} declares {plugin_spec_reader} as the reader for this sample - try calling `open_sample` with no `reader_plugin` or passing {plugin_spec_reader} explicitly.'
                        ) from e
                    raise e  # noqa: TRY201

            raise TypeError(
                f'Got unexpected type for sample ({plugin!r}, {sample!r}): {type(data)}'
            )

    def open(
        self,
        path: PathOrPaths,
        *,
        stack: bool | list[list[PathLike]] = False,
        plugin: str | None = 'napari',
        layer_type: LayerTypeName | None = None,
        **kwargs,
    ) -> list[Layer]:
        """Open a path or list of paths with plugins, and add layers to viewer.

        A list of paths will be handed one-by-one to the napari_get_reader hook
        if stack is False, otherwise the full list is passed to each plugin
        hook.

        Parameters
        ----------
        path : str or list of str
            A filepath, directory, or URL (or a list of any) to open.
        stack : bool or list[list[str]], optional
            If a list of strings is passed as ``path`` and ``stack`` is ``True``, then the
            entire list will be passed to plugins.  It is then up to individual
            plugins to know how to handle a list of paths.  If ``stack`` is
            ``False``, then the ``path`` list is broken up and passed to plugin
            readers one by one.  by default False.
            If the stack option is a list of lists containing individual paths,
            the inner lists are passedto the reader and will be stacked.
        plugin : str, optional
            Name of a plugin to use, by default builtins.  If provided, will
            force ``path`` to be read with the specified ``plugin``.
            If None, ``plugin`` will be read from preferences or inferred if just
            one reader is compatible.
            If the requested plugin cannot read ``path``, an exception will be raised.
        layer_type : str, optional
            If provided, will force data read from ``path`` to be passed to the
            corresponding ``add_<layer_type>`` method (along with any
            additional) ``kwargs`` provided to this function.  This *may*
            result in exceptions if the data returned from the path is not
            compatible with the layer_type.
        **kwargs
            All other keyword arguments will be passed on to the respective
            ``add_layer`` method.

        Returns
        -------
        layers : list
            A list of any layers that were added to the viewer.
        """
        if plugin == 'builtins':
            warnings.warn(
                'The "builtins" plugin name is deprecated and will not work in a future version. Please use "napari" instead.',
            )
            plugin = 'napari'

        paths_: list[PathLike] = (
            [os.fspath(path)]
            if isinstance(path, Path | str)
            else [os.fspath(p) for p in path]
        )

        _validate_paths_exist(paths_)

        paths: Sequence[PathOrPaths] = paths_
        # If stack is a bool and True, add an additional layer of nesting.
        if isinstance(stack, bool) and stack:
            paths = [paths_]
        # If stack is a list and True, extend the paths with the inner lists.
        elif isinstance(stack, list) and stack:
            paths = [paths_]
            paths.extend(stack)

        added: list[Layer] = []  # for layers that get added
        with progress(
            paths,
            desc='Opening Files',
            total=(
                0 if len(paths) == 1 else None
            ),  # indeterminate bar for 1 file
        ) as pbr:
            for _path in pbr:
                # If _path is a list, set stack to True
                _stack = isinstance(_path, list)
                # If _path is not a list already, make it a list.
                _path = [_path] if not isinstance(_path, list) else _path
                if plugin:
                    added.extend(
                        self._add_layers_with_plugins(
                            _path,
                            kwargs=kwargs,
                            plugin=plugin,
                            layer_type=layer_type,
                            stack=_stack,
                        )
                    )
                # no plugin choice was made
                else:
                    layers = self._open_or_raise_error(
                        _path, kwargs, layer_type, _stack
                    )
                    added.extend(layers)

        return added

    def _open_or_raise_error(
        self,
        paths: list[Path | str],
        kwargs: Dict[str, Any] | None = None,
        layer_type: LayerTypeName | None = None,
        stack: bool = False,
    ):
        """Open paths if plugin choice is unambiguous, raising any errors.

        This function will open paths if there is no plugin choice to be made
        i.e. there is a preferred reader associated with this file extension,
        or there is only one plugin available. Any errors that occur during
        the opening process are raised. If multiple plugins
        are available to read these paths, an error is raised specifying
        this.

        Errors are also raised by this function when the given paths are not
        a list or tuple, or if no plugins are available to read the files.
        This assumes all files have the same extension, as other cases
        are not yet supported.

        This function is called from ViewerModel.open, which raises any
        errors returned. The QtViewer also calls this method but catches
        exceptions and opens a dialog for users to make a plugin choice.

        Parameters
        ----------
        paths : List[Path | str]
            list of file paths to open
        kwargs : Dict[str, Any], optional
            keyword arguments to pass to layer adding method, by default {}
        layer_type : Optional[str], optional
            layer type for paths, by default None
        stack : bool or list[list[str]], optional
            True if files should be opened as a stack, by default False.
            Can also be a list containing lists of files to stack.

        Returns
        -------
        added
            list of layers added
        plugin
            plugin used to try opening paths, if any

        Raises
        ------
        TypeError
            when paths is *not* a list or tuple
        NoAvailableReaderError
            when no plugins are available to read path
        ReaderPluginError
            when reading with only available or prefered plugin fails
        MultipleReaderError
            when multiple readers are available to read the path
        """
        paths = [os.fspath(path) for path in paths]  # PathObjects -> str
        _path = paths[0]
        # we want to display the paths nicely so make a help string here
        path_message = f'[{_path}], ...]' if len(paths) > 1 else _path
        readers = _npe2.get_readers(str(_path))
        if not readers:
            raise NoAvailableReaderError(
                f'No plugin found capable of reading {path_message}.',
                paths,
            )

        plugin = get_preferred_reader(_path)
        if plugin and plugin not in readers:
            warnings.warn(
                RuntimeWarning(
                    f"Can't find {plugin} plugin associated with {path_message} files. "
                    "This may be because you've switched environments, or have uninstalled the plugin without updating the reader preference. "
                    'You can remove this preference in the preference dialog, or by editing `settings.plugins.extension2reader`.'
                )
            )
            plugin = None

        # preferred plugin exists, or we just have one plugin available
        if plugin or len(readers) == 1:
            plugin = plugin or next(iter(readers.keys()))
            try:
                added = self._add_layers_with_plugins(
                    paths,
                    kwargs=kwargs,
                    stack=stack,
                    plugin=plugin,
                    layer_type=layer_type,
                )
            # plugin failed
            except Exception as e:
                raise ReaderPluginError(
                    f'Tried opening with {plugin}, but failed.',
                    plugin,
                    paths,
                    original_error=e,
                ) from e
        # multiple plugins
        else:
            raise MultipleReaderError(
                f'Multiple plugins found capable of reading {path_message}. Select plugin from {readers} and pass to reading function e.g. `viewer.open(..., plugin=...)`.',
                list(readers.keys()),
                paths,
            )

        return added

    def _add_layers_with_plugins(
        self,
        paths: list[PathLike],
        *,
        stack: bool,
        kwargs: Dict | None = None,
        plugin: str | None = None,
        layer_type: LayerTypeName | None = None,
    ) -> list[Layer]:
        """Load a path or a list of paths into the viewer using plugins.

        This function is mostly called from self.open_path, where the ``stack``
        argument determines whether a list of strings is handed to plugins one
        at a time, or en-masse.

        Parameters
        ----------
        paths : list of str
            A filepath, directory, or URL (or a list of any) to open. If a
            list, the assumption is that the list is to be treated as a stack.
        kwargs : dict, optional
            keyword arguments that will be used to overwrite any of those that
            are returned in the meta dict from plugins.
        plugin : str, optional
            Name of a plugin to use.  If provided, will force ``path`` to be
            read with the specified ``plugin``.  If the requested plugin cannot
            read ``path``, an exception will be raised.
        layer_type : str, optional
            If provided, will force data read from ``path`` to be passed to the
            corresponding ``add_<layer_type>`` method (along with any
            additional) ``kwargs`` provided to this function.  This *may*
            result in exceptions if the data returned from the path is not
            compatible with the layer_type.
        stack : bool
            See `open` method
            Stack=False => path is unique string, and list of len(1)
            Stack=True => path is list of path

        Returns
        -------
        List[Layer]
            A list of any layers that were added to the viewer.
        """
        from napari.plugins.io import read_data_with_plugins

        assert stack is not None
        assert isinstance(paths, list)
        assert not isinstance(paths, str)
        for p in paths:
            assert isinstance(p, str)

        if stack:
            layer_data, plugin = read_data_with_plugins(
                paths, plugin=plugin, stack=stack
            )
        else:
            assert len(paths) == 1
            layer_data, plugin = read_data_with_plugins(
                paths, plugin=plugin, stack=stack
            )

        if layer_data is None:
            return []
        # glean layer names from filename. These will be used as *fallback*
        # names, if the plugin does not return a name kwarg in their meta dict.
        filenames: Iterator[PathLike]

        if len(paths) == len(layer_data):
            filenames = iter(paths)
        else:
            # if a list of paths has been returned as a list of layer data
            # without a 1:1 relationship between the two lists we iterate
            # over the first name
            filenames = itertools.repeat(paths[0])

        # add each layer to the viewer
        added: list[Layer] = []  # for layers that get added
        for data, filename in zip(layer_data, filenames, strict=False):
            basename, _ext = os.path.splitext(os.path.basename(filename))
            # actually add the layer
            if isinstance(data, Layer):
                data._set_source(Source(path=filename, reader_plugin=plugin))
                lyr = self.add_layer(data)
                current_added = [lyr]
            else:
                _data = _unify_data_and_user_kwargs(
                    data, kwargs, layer_type, fallback_name=basename
                )
                with layer_source(path=filename, reader_plugin=plugin):
                    current_added = self._add_layer_from_data(*_data)
            added.extend(current_added)
        return added

    def _add_layer_from_data(
        self,
        data,
        meta: Mapping[str, Any] | None = None,
        layer_type: str | None = None,
    ) -> list[Layer]:
        """Add arbitrary layer data to the viewer.

        Primarily intended for usage by reader plugin hooks.

        Parameters
        ----------
        data : Any
            Data in a format that is valid for the corresponding `add_*` method
            of the specified ``layer_type``.
        meta : dict, optional
            Dict of keyword arguments that will be passed to the corresponding
            `add_*` method.  MUST NOT contain any keyword arguments that are
            not valid for the corresponding method.
        layer_type : str
            Type of layer to add.  MUST have a corresponding add_* method on
            on the viewer instance.  If not provided, the layer is assumed to
            be "image", unless data.dtype is one of (np.int32, np.uint32,
            np.int64, np.uint64), in which case it is assumed to be "labels".

        Returns
        -------
        layers : list of layers
            A list of layers added to the viewer.

        Raises
        ------
        ValueError
            If ``layer_type`` is not one of the recognized layer types.
        TypeError
            If any keyword arguments in ``meta`` are unexpected for the
            corresponding `add_*` method for this layer_type.

        Examples
        --------
        A typical use case might be to upack a tuple of layer data with a
        specified layer_type.

        >>> viewer = napari.Viewer()
        >>> data = (
        ...     np.random.random((10, 2)) * 20,
        ...     {'face_color': 'blue'},
        ...     'points',
        ... )
        >>> viewer._add_layer_from_data(*data)

        """
        if layer_type is None or layer_type == '':
            # assumes that big integer type arrays are likely labels.
            layer_type = guess_labels(data)
        else:
            layer_type = layer_type.lower()

        if layer_type not in layers.NAMES:
            raise ValueError(
                f"Unrecognized layer_type: '{layer_type}'. Must be one of: {layers.NAMES}."
            )

        try:
            add_method = getattr(self, 'add_' + layer_type)
            layer = add_method(data, **(meta or {}))
        except TypeError as exc:
            if 'unexpected keyword argument' not in str(exc):
                raise
            bad_key = str(exc).split('keyword argument ')[-1]
            raise TypeError(
                f'_add_layer_from_data received an unexpected keyword argument ({bad_key}) for layer type {layer_type}'
            ) from exc
        return layer if isinstance(layer, list) else [layer]

    add_labels = create_add_method(Labels)
    add_points = create_add_method(Points)
    add_shapes = create_add_method(Shapes)
    add_surface = create_add_method(Surface)
    add_tracks = create_add_method(Tracks)
    add_vectors = create_add_method(Vectors)


def _normalize_layer_data(data: LayerData) -> FullLayerData:
    """Accepts any layerdata tuple, and returns a fully qualified tuple.

    Parameters
    ----------
    data : LayerData
        1-, 2-, or 3-tuple with (data, meta, layer_type).

    Returns
    -------
    FullLayerData
        3-tuple with (data, meta, layer_type)

    Raises
    ------
    ValueError
        If data has len < 1 or len > 3, or if the second item in ``data`` is
        not a ``dict``, or the third item is not a valid layer_type ``str``
    """
    if not isinstance(data, tuple) and 0 < len(data) < 4:
        raise ValueError('LayerData must be a 1-, 2-, or 3-tuple')

    _data = list(data)
    if len(_data) > 1:
        if not isinstance(_data[1], MutableMapping):
            raise ValueError(
                'The second item in a LayerData tuple must be a dict or other MutableMapping.'
            )
    else:
        _data.append({})
    if len(_data) > 2:
        if _data[2] not in layers.NAMES:
            raise ValueError(
                f'The third item in a LayerData tuple must be one of: {layers.NAMES!r}.'
            )
    else:
        _data.append(guess_labels(_data[0]))
    return tuple(_data)  # pyrefly: ignore [bad-return]


def _unify_data_and_user_kwargs(
    data: LayerData,
    kwargs: dict | None = None,
    layer_type: LayerTypeName | None = None,
    fallback_name: str | None = None,
) -> FullLayerData:
    """Merge data returned from plugins with options specified by user.

    If ``data == (data_, meta_, type_)``.  Then:

    - ``kwargs`` will be used to update ``meta_``
    - ``layer_type`` will replace ``type_`` and, if provided, ``meta_`` keys
        will be pruned to layer_type-appropriate kwargs
    - ``fallback_name`` is used if ``not meta_.get('name')``

    .. note:

        If a user specified both layer_type and additional keyword arguments
        to viewer.open(), it is their responsibility to make sure the kwargs
        match the layer_type.

    Parameters
    ----------
    data : LayerData
        1-, 2-, or 3-tuple with (data, meta, layer_type) returned from plugin.
    kwargs : dict, optional
        User-supplied keyword arguments, to override those in ``meta`` supplied
        by plugins.
    layer_type : str, optional
        A user-supplied layer_type string, to override the ``layer_type``
        declared by the plugin.
    fallback_name : str, optional
        A name for the layer, to override any name in ``meta`` supplied by the
        plugin.

    Returns
    -------
    FullLayerData
        Fully qualified LayerData tuple with user-provided overrides.
    """
    data_, meta_, type_ = _normalize_layer_data(data)

    if layer_type:
        # the user has explicitly requested this be a certain layer type
        # strip any kwargs from the plugin that are no longer relevant
        meta_ = prune_kwargs(meta_, layer_type)
        type_ = layer_type

    if not isinstance(meta_, dict):
        meta_ = dict(meta_)

    if kwargs:
        # if user provided kwargs, use to override any meta dict values that
        # were returned by the plugin. We only prune kwargs if the user did
        # *not* specify the layer_type. This means that if a user specified
        # both layer_type and additional keyword arguments to viewer.open(),
        # it is their responsibility to make sure the kwargs match the
        # layer_type.
        meta_.update(prune_kwargs(kwargs, type_) if not layer_type else kwargs)

    if not meta_.get('name') and fallback_name:
        meta_['name'] = fallback_name
    return data_, meta_, type_


def prune_kwargs(kwargs: Mapping[str, Any], layer_type: str) -> dict[str, Any]:
    """Return copy of ``kwargs`` with only keys valid for ``add_<layer_type>``

    Parameters
    ----------
    kwargs : dict
        A key: value mapping where some or all of the keys are parameter names
        for the corresponding ``Viewer.add_<layer_type>`` method.
    layer_type : str
        The type of layer that is going to be added with these ``kwargs``.

    Returns
    -------
    pruned_kwargs : dict
        A key: value mapping where all of the keys are valid parameter names
        for the corresponding ``Viewer.add_<layer_type>`` method.

    Raises
    ------
    ValueError
        If ``ViewerModel`` does not provide an ``add_<layer_type>`` method
        for the provided ``layer_type``.

    Examples
    --------
    >>> test_kwargs = {
    ...     'scale': (0.75, 1),
    ...     'blending': 'additive',
    ...     'size': 10,
    ... }
    >>> prune_kwargs(test_kwargs, 'image')
    {'scale': (0.75, 1), 'blending': 'additive'}

    >>> # only labels has the ``num_colors`` argument
    >>> prune_kwargs(test_kwargs, 'points')
    {'scale': (0.75, 1), 'blending': 'additive', 'size': 10}
    """
    add_method = getattr(ViewerModel, 'add_' + layer_type, None)
    if not add_method or layer_type == 'layer':
        raise ValueError(f'Invalid layer_type: {layer_type}')

    # get valid params for the corresponding add_<layer_type> method
    valid = valid_add_kwargs()[layer_type]
    return {k: v for k, v in kwargs.items() if k in valid}


@lru_cache(maxsize=1)
def valid_add_kwargs() -> dict[str, set[str]]:
    """Return a dict where keys are layer types & values are valid kwargs."""
    valid = {}
    for meth in dir(ViewerModel):
        if not meth.startswith('add_') or meth[4:] == 'layer':
            continue
        params = inspect.signature(getattr(ViewerModel, meth)).parameters
        valid[meth[4:]] = set(params) - {'self', 'kwargs'}
    return valid
