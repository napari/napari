from __future__ import annotations

import typing
from typing import Any, Literal, Self
from weakref import WeakSet

import magicgui as mgui

from napari.components.viewer_model import ViewerModel
from napari.utils import _magicgui
from napari.utils.events.event_utils import disconnect_events

if typing.TYPE_CHECKING:
    # helpful for IDE support
    from collections.abc import Sequence
    from pathlib import Path

    import numpy as np

    from napari.types import ScreenshotArray
    from napari.window import Window


@mgui.register_type(bind=_magicgui.proxy_viewer_ancestor)
class Viewer(ViewerModel):
    """Napari ndarray viewer.

    Parameters
    ----------
    title : string, optional
        The title of the viewer window. By default 'napari'.
    ndisplay : {2, 3}, optional
        Number of displayed dimensions. By default 2.
    order : tuple of int, optional
        Order in which dimensions are displayed where the last two or last
        three dimensions correspond to row x column or plane x row x column if
        ndisplay is 2 or 3. By default None
    axis_labels : list of str, optional
        Dimension names. By default they are labeled with sequential numbers
    show : bool, optional
        Whether to show the viewer after instantiation. By default True.
    show_welcome_screen : bool, optional
        Whether to show the welcome screen when no layers are present. By
        default True.
    """

    _window: Window
    _instances: typing.ClassVar[WeakSet[Viewer]] = WeakSet()

    def __init__(
        self,
        *,
        title: str = 'napari',
        ndisplay: Literal[2, 3] = 2,
        order: Sequence[int] = (),
        axis_labels: Sequence[str] = (),
        show: bool = True,
        show_welcome_screen: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            title=title,
            ndisplay=ndisplay,
            order=order,
            axis_labels=axis_labels,
            **kwargs,
        )
        # we delay initialization of plugin system to the first instantiation
        # of a viewer... rather than just on import of plugins module
        from napari.plugins import _initialize_plugins

        # having this import here makes all of Qt imported lazily, upon
        # instantiating the first Viewer.
        from napari.window import Window

        _initialize_plugins()

        self._window = Window(
            self, show=show, show_welcome_screen=show_welcome_screen
        )
        self._instances.add(self)

    def __new__(cls, *args: Any, **kwargs: Any) -> Self:
        """Overload __new__ to facilitate temporary monkey-patching.

        This method simplifies scenarios where temporary patching of `__new__`
        is needed—for example, to ensure only one viewer instance exists
        when scripts are dropped into the viewer.

        By default, Python implicitly calls `object.__new__(cls)` with only one argument (`cls`).
        However, once `__new__` is explicitly overridden or patched, Python automatically
        forwards all constructor arguments (`*args` and `**kwargs`) to it, causing signature mismatches.

        Thus, directly assigning a patched function like this:

        >>> old_new = Viewer.__new__
        >>> Viewer.__new__ = lambda cls, *args, **kwargs: list(cls._instances)[0]
        >>> # code creating a Viewer instance...
        >>> Viewer.__new__ = old_new

        may fail afterward because the restored original `__new__` (typically `object.__new__`)
        doesn't accept extra arguments, raising a TypeError.

        This explicit override accepts arbitrary arguments but intentionally discards them,
        forwarding only the class to `object.__new__`, thus making temporary patching safe and convenient.
        """
        return super().__new__(cls)

    # Expose private window publicly. This is needed to keep window off pydantic model
    @property
    def window(self) -> Window:
        return self._window

    def wait_for_slices(self, timeout: float | None = None) -> None:
        """Wait for this viewer to load and apply the requested slices.

        With asynchronous slicing, a script can keep running while a new
        plane loads. Use this method if the next step needs the new data.
        Screenshots and exports already wait for the slices they need.

        .. versionadded:: 0.11.0

        Parameters
        ----------
        timeout : float or None
            Seconds to wait in total. The default, None, waits indefinitely.
            A running callback cannot be interrupted.

        Raises
        ------
        TimeoutError
            If slices are still pending when the timeout expires.
        RuntimeError
            If called outside the Qt thread or from a callback that runs
            while requesting slices, applying them, or capturing an image.

        Notes
        -----
        If a callback requests another slice while a slice is being applied,
        this method waits for that slice too. It does not run timers or
        redraw the canvas. After a zoom, the viewer may only request new
        multiscale tiles on the next draw.

        Napari reports read errors separately. If a read fails, the
        previous slice may still be displayed.

        Examples
        --------
        Select plane 3 in a stack and wait for it to load.

        >>> viewer.dims.set_current_step(0, 3)
        >>> viewer.wait_for_slices(timeout=5)
        """
        self.window._qt_viewer._wait_until_slices_applied(timeout=timeout)

    def wait_until_idle(self, timeout: float = 5.0) -> None:
        """Process GUI events until this viewer's view and slices settle.

        Use this in a script after changing the view or scheduling a GUI
        update. Each pass runs ready Qt callbacks, checks which tiles the
        view needs and applies any requested slices. The wait ends after a
        pass with no new slice requests, view size changes or notifications
        from this viewer's dimensions, camera, grid or layers.

        .. versionadded:: 0.11.0

        Parameters
        ----------
        timeout : float
            Total time to wait in seconds. Must be finite and positive.
            A callback already running can exceed this limit.

        Raises
        ------
        TimeoutError
            If the viewer does not settle within the timeout.
        RuntimeError
            If the viewer closes, the call is outside the Qt thread, or
            another idle wait, slice update or capture is in progress.
        ValueError
            If the timeout is not finite and positive.

        Notes
        -----
        Call from a top-level script. Timers, user input and callbacks in
        other windows can run and change the selected plane. A callback
        that only schedules another callback can leave work pending.
        Continuous updates to this viewer can cause a timeout.

        Tiles are chosen for the current layout. Showing a hidden window
        can change that layout. Read errors are reported separately and
        may leave the previous slice visible.

        To load the selected plane without running timers, use
        :meth:`wait_for_slices`. Screenshots and exports already wait for
        the slices they need.

        Examples
        --------
        Load the multiscale tiles needed after zooming in.

        >>> viewer.scene.camera.zoom *= 2
        >>> viewer.wait_until_idle()
        """
        if not hasattr(self.window, '_qt_window'):
            raise RuntimeError('Cannot wait for a closed viewer')
        self.window._qt_viewer._wait_until_idle(timeout)

    def update_console(
        self, variables: dict[str, Any] | str | list[str] | tuple[str, ...]
    ) -> None:
        """Update console's namespace with desired variables.

        Parameters
        ----------
        variables : dict, str or list/tuple of str
            The variables to inject into the console's namespace.  If a dict, a
            simple update is done.  If a str, the string is assumed to have
            variable names separated by spaces.  A list/tuple of str can also
            be used to give the variable names.  If just the variable names are
            give (list/tuple/str) then the variable values looked up in the
            callers frame.
        """
        if self.window._qt_viewer._console is None:
            self.window._qt_viewer.add_to_console_backlog(variables)
            return
        assert self.window._qt_viewer.console is not None
        self.window._qt_viewer.console.push(variables)

    def export_figure(
        self,
        path: str | None = None,
        *,
        scale_factor: float = 1,
        flash: bool = False,
    ) -> ScreenshotArray:
        """Export an image of the full extent of the displayed layer data.

        This function finds a tight boundary around the data, resets the view
        around that boundary, takes a screenshot for which each pixel is equal
        to the pixel resolution of the data, then restores the previous zoom
        and canvas sizes.

        The pixel resolution can be upscaled or downscaled by the given
        `scale_factor`. For example, an image with 800 x 600 pixels with
        scale_factor 1 will be saved as 800 x 600, or 1200 x 900 with
        scale_factor 1.5.

        For anisotropic images, the resolution is set by the highest-resolution
        dimension. For an anisotropic 800 x 600 image with scale set to
        [0.25, 0.5], the screenshot will be 800 x 1200, or 1200 x 1800 with a
        scale_factor of 1.5.

        Upscaling will be done using the interpolation mode set on each layer.

        Parameters
        ----------
        path : str, optional
            Filename for saving screenshot image.
        scale_factor : float
            By default, the zoom will export approximately 1 pixel per
            smallest-scale pixel on the viewer. For example, if a layer has
            scale 0.004nm/pixel and another has scale 1µm/pixel, the exported
            figure will have 0.004nm/pixel. Upscaling by 2 will produce a
            figure with 0.002nm/pixel through the interpolation mode set on
            each layer.
        flash : bool
            Flag to indicate whether flash animation should be shown after
            the screenshot was captured. By default, False.

        Returns
        -------
        image : array
            Numpy array of type ubyte and shape (h, w, 4). Index [0, 0] is the
            upper-left corner of the rendered region.
        """
        return self.window.export_figure(
            path=path,
            scale=scale_factor,
            flash=flash,
        )

    def export_rois(
        self,
        rois: list[np.ndarray],
        paths: str | Path | Sequence[str | Path] | None = None,
        scale: float = 1.0,
    ) -> list[ScreenshotArray]:
        """Export the given rectangular rois to specified file paths.

        Iteratively take a screenshot of each given roi. Note that 3D rois
        or taking rois when number of dimensions displayed in the viewer
        canvas is 3, is currently not supported.

        Parameters
        ----------
        rois: list of np.ndarray
            A list of arrays with each having shape (4, 2) representing a
            rectangular roi.
        paths: str, Path, sequence of str or Path, optional
            Where to save the rois. If a string or a Path, a directory will
            be created if it does not exist yet and screenshots will be saved
            with filename `roi_{n}.png` where n is the nth roi. If paths is
            a list of either string or paths, these need to be the full paths
            of where to store each individual roi. In this case
            the length of the list and the number of rois must match.
            If None, the screenshots will only be returned
            and not saved to disk.
        scale: float, optional
            Scale factor used to increase resolution of canvas for the screenshot.
            By default, uses the displayed scale.

        Returns
        -------
        screenshot_list: list
            The list containing all the screenshots.
        """
        # Check to see if roi has shape (n,2,2)
        screenshot_list = self.window._qt_viewer.export_rois(
            rois, paths=paths, scale=scale
        )

        return screenshot_list

    def screenshot(
        self,
        path: str | None = None,
        *,
        size: tuple[int, int] | None = None,
        scale: float | None = None,
        canvas_only: bool = True,
        flash: bool = False,
    ) -> ScreenshotArray:
        """Take currently displayed screen and convert to an image array.

        Parameters
        ----------
        path : str, optional
            Filename for saving screenshot image.
        size : tuple of two ints, optional
            Size (resolution height x width) of the screenshot. By default, the currently
            displayed size. Only used if `canvas_only` is True.
        scale : float, optional
            Scale factor used to increase resolution of canvas for the screenshot.
            By default, the currently displayed resolution.Only used if `canvas_only` is
            True.
        canvas_only : bool
            If True, screenshot shows only the image display canvas, and if False include
            the napari viewer frame in the screenshot, By default, True.
        flash : bool
            Flag to indicate whether flash animation should be shown after
            the screenshot was captured.
            By default, False.

        Returns
        -------
        image : array
            Numpy array of type ubyte and shape (h, w, 4). Index [0, 0] is the
            upper-left corner of the rendered region.
        """
        return self.window.screenshot(
            path=path,
            size=size,
            scale=scale,
            flash=flash,
            canvas_only=canvas_only,
        )

    def show(self, *, block: bool = False) -> None:
        """Resize, show, and raise the viewer window."""
        self.window.show(block=block)

    def close(self) -> None:
        """Close the viewer window."""
        # Shutdown the slicer first to avoid processing any more tasks.
        self._layer_slicer.shutdown()
        # Disconnect changes to dims before removing layers one-by-one
        # to avoid any unnecessary slicing.
        disconnect_events(self.dims.events, self)
        # The canvas is deleted with the window, so it does not need to
        # update its scene graph after the layers are removed. The window is
        # gone if the viewer was already closed.
        if hasattr(self.window, '_qt_window'):
            self.window._qt_viewer.canvas._closing = True
        # Remove all the layers from the viewer
        self.layers.clear()
        # Close the main window
        self.window.close()

        self._instances.discard(self)

    @classmethod
    def close_all(cls) -> int:
        """
        Class method, Close all existing viewer instances.

        This is mostly exposed to avoid leaking of viewers when running tests.
        As having many non-closed viewer can adversely affect performances.

        It will return the number of viewer closed.

        Returns
        -------
        int
            number of viewer closed.

        """
        # copy to not iterate while changing.
        viewers = list(cls._instances)
        ret = len(viewers)
        for viewer in viewers:
            viewer.close()
        return ret


def current_viewer() -> Viewer | None:
    """Return the currently active napari viewer."""
    try:
        from napari._qt.qt_main_window import _QtMainWindow
    except ImportError:
        return None
    else:
        return _QtMainWindow.current_viewer()
