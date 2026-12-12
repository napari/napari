from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, TypeAlias, cast

import numpy as np
from vispy.scene import ArcballCamera, BaseCamera, PanZoomCamera
from vispy.scene.cameras.arcball import _arcball
from vispy.util.quaternion import Quaternion

from napari.utils.camera_orientations import (
    angles_from_view_and_up_directions,
    view_and_up_directions_from_angles,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from vispy.scene.widgets.viewbox import ViewBox
    from vispy.util.event import Event as VispyEvent

    from napari.components import Camera, Dims
    from napari.utils.camera_orientations import AxesOrientation3D


EulerAngles: TypeAlias = tuple[float, float, float]
Vector3D: TypeAlias = tuple[float, float, float]


def _get_vispy_flipped_axes(
    orientation: AxesOrientation3D,
    ndisplay: Literal[2, 3] = 2,
) -> tuple[int, int, int]:
    # Note: the Vispy axis order is xyz, or horizontal, vertical, depth,
    # while the napari axis order is zyx / plane-row-column, or depth, vertical,
    # horizontal — i.e. it is exactly inverted. This switch happens when data
    # is passed from napari to Vispy, usually with a transposition. In the camera
    # models, this means that the order of these orientations appear in the
    # opposite order to that in napari.components.Camera.
    #
    # Note that the default Vispy camera orientations come from Vispy, not from us.
    vispy_default_orientation = (
        ('right', 'up', 'towards')
        if ndisplay == 2
        else ('right', 'down', 'away')
    )

    # Vispy uses xyz coordinates; napari uses zyx coordinates, so we invert
    orientation_xyz = orientation[::-1]
    # The Vispy camera flip is a tuple of three ints in {0, 1}, indicating
    # whether they are flipped relative to the Vispy default.
    return cast(
        tuple[int, int, int],
        tuple(
            int(ori != default_ori)
            for ori, default_ori in zip(
                orientation_xyz, vispy_default_orientation, strict=True
            )
        ),
    )


def _quaternion_to_matrix(
    quat: Quaternion,
) -> np.ndarray:
    """Return the rotation matrix for a VisPy quaternion.

    VisPy derives its rotation from the quaternion axis-angle, permuting the
    vector part as (x, z, y) [NOTE THE WRONG ORDER!!!].
    See #8281 for some discussion on this quirk and why we keep it around.

    Parameters
    ----------
    quat : vispy.util.quaternion.Quaternion
        The VisPy quaternion as rendered by the VisPy 3D camera.

    Returns
    -------
    np.ndarray
        The (3, 3) rotation matrix in VisPy (xyz) coordinates.
    """
    from scipy.spatial.transform import Rotation

    w, x, y, z = quat.w, quat.x, quat.y, quat.z
    # order is nonstandard!
    return Rotation.from_quat([x, z, y, w]).as_matrix().T


def _matrix_to_quaternion(
    matrix: np.ndarray,
) -> Quaternion:
    """Return the VisPy quaternion for the given rotation matrix.

    The inverse of :func:`_quaternion_to_matrix`.
    """
    from scipy.spatial.transform import Rotation

    qx, qy, qz, qw = Rotation.from_matrix(matrix.T).as_quat()
    # order is nonstandard!
    return Quaternion(qw, qx, qz, qy)


def _directions_to_vispy_quat(
    view_direction: Vector3D,
    up_direction: Vector3D,
    orientation: AxesOrientation3D,
) -> Quaternion:
    """Return the VisPy quaternion from the given napari view and up directions."""
    flipped_axes = _get_vispy_flipped_axes(orientation, ndisplay=3)
    factors = np.where(flipped_axes, -1, 1)
    # zyx -> xyz flip
    view_row = factors * np.asarray(view_direction)[::-1]
    up_row = factors * np.asarray(up_direction)[::-1]
    matrix = np.stack([np.cross(view_row, up_row), view_row, up_row])
    return _matrix_to_quaternion(matrix)


def napari_angles_to_vispy_quat(
    angles: EulerAngles,
    orientation: AxesOrientation3D,
) -> Quaternion:
    """Return the VisPy quaternion for the given napari camera angles.

    Parameters
    ----------
    angles : 3-tuple of float
        Euler angles of the 3D camera, in degrees.
    orientation : 3-tuple of str
        The napari orientation, with depth, vertical, and horizontal components,
        in napari (zyx) order.

    Returns
    -------
    vispy.util.quaternion.Quaternion
        The VisPy quaternion rendering the given camera angles.
    """
    view, up = view_and_up_directions_from_angles(angles, orientation)
    return _directions_to_vispy_quat(view, up, orientation)


def vispy_quat_to_napari_angles(
    quat: Quaternion,
    orientation: AxesOrientation3D,
) -> EulerAngles:
    """Return the napari camera angles for the given VisPy quaternion.

    Parameters
    ----------
    quat : vispy.util.quaternion.Quaternion
        The VisPy quaternion as rendered by the VisPy 3D camera.
    orientation : 3-tuple of str
        The napari orientation, with depth, vertical, and horizontal components,
        in napari (zyx) order.

    Returns
    -------
    3-tuple of float
        Euler angles (rx, ry, rz) of the 3D camera, in degrees.
    """
    matrix = _quaternion_to_matrix(quat)
    flipped_axes = _get_vispy_flipped_axes(orientation, ndisplay=3)
    factors = np.where(flipped_axes, -1, 1)
    # Undo the flips and switch from VisPy (xyz) to napari (zyx) coordinates.
    view_direction = tuple((factors * matrix[1])[::-1])
    up_direction = tuple((factors * matrix[2])[::-1])
    return angles_from_view_and_up_directions(
        view_direction, up_direction, orientation
    )


class VispyCamera:
    """Vipsy camera for both 2D and 3D rendering.

    Parameters
    ----------
    view : vispy.scene.widgets.viewbox.ViewBox
        Viewbox for current scene.
    camera : napari.components.Camera
        napari camera model.
    dims : napari.components.Dims
        napari dims model.
    """

    def __init__(self, view: ViewBox, camera: Camera, dims: Dims) -> None:
        self._view = view
        self._camera = camera
        self._dims = dims

        # Create 2D camera
        self._2D_camera = MouseToggledPanZoomCamera(aspect=1)

        # Create 3D camera
        self._3D_camera = MouseToggledArcballCamera(fov=0)
        self._3D_camera.rotation_scale_source = lambda: (
            self._camera._rotation_scale
        )

        self._view.camera = (
            self._2D_camera if dims.ndisplay == 2 else self._3D_camera
        )
        self._last_viewbox_size = np.array((0, 0))

        self._dims.events.ndisplay.connect(
            self._on_ndisplay_change, position='first'
        )
        self._camera.events.center.connect(self._on_center_change)
        self._camera.events.zoom.connect(self._on_zoom_change)
        self._camera.events.angles.connect(self._on_angles_change)
        self._camera.events.perspective.connect(self._on_perspective_change)
        self._camera.events.mouse_pan.connect(self._on_mouse_toggles_change)
        self._camera.events.mouse_zoom.connect(self._on_mouse_toggles_change)
        self._camera.events.orientation.connect(self._on_orientation_change)

    @property
    def angles(self) -> EulerAngles:
        """3-tuple: Euler angles of camera in 3D viewing, in degrees.
        Note that angles might be different than the ones that might have generated the quaternion.
        """

        if isinstance(self._view.camera, MouseToggledArcballCamera):
            return vispy_quat_to_napari_angles(
                self._view.camera._quaternion, self._camera.orientation
            )

        return (0, 0, 0)

    @angles.setter
    def angles(self, angles: Sequence[float]) -> None:
        if self.angles == tuple(angles):
            return

        # Only update angles if current camera is 3D camera
        if isinstance(self._view.camera, MouseToggledArcballCamera):
            quat = napari_angles_to_vispy_quat(
                self._camera.angles, self._camera.orientation
            )
            self._view.camera.set_state(_quaternion=quat)

    @property
    def center(self) -> Vector3D:
        """tuple: Center point of camera view for 2D or 3D viewing."""
        if isinstance(self._view.camera, MouseToggledArcballCamera):
            center = tuple(self._view.camera.center)
        else:
            # in 2D, we arbitrarily choose 0.0 as the center in z
            center = (*self._view.camera.center[:2], 0.0)
        # switch from VisPy xyz ordering to NumPy prc ordering
        return center[::-1]  # pyrefly: ignore [bad-return]

    @center.setter
    def center(self, center: Sequence[float]) -> None:
        if self.center == tuple(center):
            return
        self._view.camera.center = center[::-1]
        self._view.camera.view_changed()

    @property
    def zoom(self) -> float:
        """float: Scale from canvas pixels to world pixels."""
        viewbox_size = np.array(self._view.rect.size)
        if isinstance(self._view.camera, MouseToggledArcballCamera):
            # For fov = 0.0 normalize scale factor by canvas size to get scale factor.
            # Note that the scaling is stored in the `_projection` property of the
            # camera which is updated in vispy here
            # https://github.com/vispy/vispy/blob/v0.6.5/vispy/scene/cameras/perspective.py#L301-L313
            scale = self._view.camera.scale_factor
        else:
            scale = np.array(
                [self._view.camera.rect.width, self._view.camera.rect.height]
            )
            # we just never want this to be zero; however, ideally we should block zooming
            # itself (currently we rely on vispy to do camera callbacks so we can't do this)
            # other stuff breaks at lower than 1e-8, so we shhouldn't go there...
            scale = np.clip(scale, 1e-8, np.inf)
        zoom = np.min(viewbox_size / scale)
        return zoom

    @zoom.setter
    def zoom(self, zoom: float) -> None:
        if self.zoom == zoom:
            return
        viewbox_size = np.array(self._view.rect.size)
        scale = np.array(viewbox_size) / zoom
        if isinstance(self._view.camera, MouseToggledArcballCamera):
            self._view.camera.scale_factor = np.min(scale)
        else:
            # Set view rectangle, as left, right, width, height
            corner = np.subtract(self._view.camera.center[:2], scale / 2)
            self._view.camera.rect = tuple(corner) + tuple(scale)

    @property
    def perspective(self) -> float:
        """Field of view of camera (only visible in 3D mode)."""
        return self._3D_camera.fov

    @perspective.setter
    def perspective(self, perspective: float) -> None:
        if self.perspective == perspective:
            return
        self._3D_camera.fov = perspective
        self._view.camera.view_changed()

    @property
    def mouse_zoom(self) -> bool:
        return self._view.camera.mouse_zoom

    @mouse_zoom.setter
    def mouse_zoom(self, mouse_zoom: bool) -> None:
        self._view.camera.mouse_zoom = mouse_zoom

    @property
    def mouse_pan(self) -> bool:
        return self._view.camera.mouse_pan

    @mouse_pan.setter
    def mouse_pan(self, mouse_pan: bool) -> None:
        self._view.camera.mouse_pan = mouse_pan

    def _on_ndisplay_change(self) -> None:
        # remove previous camera from children
        self._view.camera.parent = None
        if self._dims.ndisplay == 3:
            self._view.camera = self._3D_camera
            self._on_angles_change()
        else:
            self._view.camera = self._2D_camera

        self._on_mouse_toggles_change()
        self._on_center_change()
        self._on_zoom_change()
        self._on_orientation_change()
        self._on_perspective_change()

    def _on_mouse_toggles_change(self) -> None:
        self.mouse_pan = self._camera.mouse_pan
        self.mouse_zoom = self._camera.mouse_zoom

    def _on_center_change(self) -> None:
        self.center = self._camera.center[-self._dims.ndisplay :]

    def _on_zoom_change(self) -> None:
        self.zoom = self._camera.zoom

    def _on_orientation_change(self) -> None:
        self._2D_camera.flip = _get_vispy_flipped_axes(
            self._camera.orientation, ndisplay=2
        )
        self._3D_camera.flip = _get_vispy_flipped_axes(
            self._camera.orientation, ndisplay=3
        )

    def _on_perspective_change(self) -> None:
        self.perspective = self._camera.perspective

    def _on_angles_change(self) -> None:
        with self._camera.events.angles.blocker():
            self.angles = self._camera.angles

    def on_draw(self, _event: VispyEvent) -> None:
        """Called whenever the canvas is drawn.

        Update camera model angles, center, and zoom.
        """
        # if the viewboxsize changed since last time, we need to update
        viewbox_size = np.array(self._view.rect.size)
        if not np.allclose(self._last_viewbox_size, viewbox_size):
            self._last_viewbox_size = viewbox_size
            self._on_ndisplay_change()

        if not np.allclose(self.angles, self._camera.angles) and isinstance(
            self._view.camera,
            MouseToggledArcballCamera,
        ):
            with self._camera.events.angles.blocker(self._on_angles_change):
                self._camera.angles = self.angles
        if not np.allclose(self.center, self._camera.center):
            with self._camera.events.center.blocker(self._on_center_change):
                self._camera.center = self.center
        if not np.allclose(self.zoom, self._camera.zoom):
            with self._camera.events.zoom.blocker(self._on_zoom_change):
                self._camera.zoom = self.zoom
        if not np.allclose(self.perspective, self._camera.perspective):
            with self._camera.events.perspective.blocker(
                self._on_perspective_change
            ):
                self._camera.perspective = self.perspective


def add_mouse_pan_zoom_toggles(
    vispy_camera_cls: type[BaseCamera],
) -> type[BaseCamera]:
    """Add separate mouse pan and mouse zoom toggles to VisPy.

    By default, VisPy uses an ``interactive`` toggle that turns *both*
    panning and zooming on and off. This decorator adds separate toggles,
    ``mouse_pan`` and ``mouse_zoom``, to enable controlling them
    separately.

    This also overrides viewbox_mouse_event and viewbox_key_event which are
    called unnecessarily for us and cause exceptions in some cases.

    Parameters
    ----------
    vispy_camera_cls : Type[vispy.scene.cameras.BaseCamera]
        A VisPy camera class to decorate.

    Returns
    -------
    A decorated VisPy camera class.
    """

    class _vispy_camera_cls(vispy_camera_cls):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.mouse_pan = True
            self.mouse_zoom = True

        def viewbox_mouse_event(self, event: VispyEvent) -> None:
            if (
                self.mouse_zoom
                and event.type in ('mouse_wheel', 'gesture_zoom')
            ) or (
                self.mouse_pan
                and event.type
                in ('mouse_move', 'mouse_press', 'mouse_release')
            ):
                super().viewbox_mouse_event(event)
            else:
                event.handled = False

        def viewbox_resize_event(self, event: VispyEvent) -> None:
            # due to the 2d/3d switching of cameras, sometimes we momentarily
            # try to update cameras that are not in the scenegraph;
            # in that case, we can just skip the update
            if self not in event.source.scene.children:
                return
            super().viewbox_resize_event(event)

        def viewbox_key_event(self, event: VispyEvent) -> None:
            """ViewBox key event handler.

            Parameters
            ----------
            event : vispy.util.event.Event
                The vispy event that triggered this method.
            """
            return

    return _vispy_camera_cls


MouseToggledPanZoomCamera = add_mouse_pan_zoom_toggles(PanZoomCamera)


class MouseToggledArcballCamera(add_mouse_pan_zoom_toggles(ArcballCamera)):  # type: ignore[misc]
    """Arcball camera whose drag rotation can be scaled down.

    ``rotation_scale_source`` returns the fraction of each drag's arcball
    rotation to apply (1 when unset).
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.rotation_scale_source: Callable[[], float] | None = None

    def _update_rotation(self, event: VispyEvent) -> None:
        scale = 1.0
        if self.rotation_scale_source is not None:
            scale = float(self.rotation_scale_source())
        if not np.isfinite(scale) or scale >= 1.0:
            super()._update_rotation(event)
            return
        p2 = event.pos[:2]
        if self._event_value is None:
            self._event_value = p2
        wh = self._viewbox.size
        p1 = self._event_value[:2]
        # the same incremental rotation vispy applies, with its angle scaled
        step = Quaternion(*_arcball(p2, wh)) * Quaternion(*_arcball(p1, wh))
        if step.w < 0:
            # The arcball's product of two pure quaternions has a negative
            # scalar part: the same rotation written the long way round
            # (angle 2*pi - theta). Scale the short way, theta.
            step = Quaternion(-step.w, -step.x, -step.y, -step.z)
        angle, x, y, z = step.get_axis_angle()
        step = Quaternion.create_from_axis_angle(
            angle * max(scale, 0.0), x, y, z
        )
        self._quaternion = step * self._quaternion
        self._event_value = p2
        self.view_changed()
