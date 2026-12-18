"""Convenience function for creating a viewer and adding image data.

This module provides the `imshow` function.
"""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, overload

from napari.components.dims import Dims
from napari.layers import Image
from napari.viewer import Viewer

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy.typing as npt

    from napari.layers.image._image_constants import InterpolationStr
    from napari.layers.utils.plane import ClippingPlane, SlicingPlane
    from napari.types import ArrayLike
    from napari.utils.colormaps.colormap_utils import ValidColormapArg
    from napari.utils.transforms import Affine
    from napari.utils.transforms._units import UnitsLike

    # the clipping planes of one layer
    ClippingPlanes: TypeAlias = dict | Sequence[dict | ClippingPlane]

__all__ = ['imshow']

_viewer_params = inspect.signature(Viewer).parameters


def _make_viewer_then(
    add_method: str,
    /,
    *args: Any,
    viewer: Viewer | None = None,
    **kwargs: Any,
) -> tuple[Viewer, Any]:
    """Create a viewer, call given add_* method, then return viewer and layer.

    This function will be deprecated soon (See #4693)

    Parameters
    ----------
    add_method : str
        Which ``add_`` method to call on the viewer, e.g. `add_image`,
        or `add_labels`.
    *args : list
        Positional arguments for the ``add_`` method.
    viewer : Viewer, optional
        A pre-existing viewer, which will be used provided, rather than
        creating a new one.
    **kwargs : dict
        Keyword arguments for either the `Viewer` constructor or for the
        ``add_`` method.

    Returns
    -------
    viewer : napari.Viewer
        The created viewer, or the same one that was passed in, if given.
    layer(s): napari.layers.Layer or List[napari.layers.Layer]
        The value returned by the add_method. Can be a list of layers if
        ``add_image`` is called with a ``channel_axis=`` keyword
        argument.
    """
    viewer_kwargs = {
        k: kwargs.pop(k)
        for k in list(kwargs)
        if k in _viewer_params
        # not passing `axis_labels` to viewer kwargs as it inherits from the layer
        if k != 'axis_labels'
    }
    # separate dims kwargs because we want to set those after adding data
    dims_kwargs = {
        k: viewer_kwargs.pop(k)
        for k in list(viewer_kwargs)
        if k in Dims.model_fields
    }
    if viewer is None:
        viewer = Viewer(**viewer_kwargs)
    kwargs.update(kwargs.pop('kwargs', {}))
    method = getattr(viewer, add_method)
    added = method(*args, **kwargs)
    if isinstance(added, list):
        added = tuple(added)
    for arg_name, arg_val in dims_kwargs.items():
        if arg_val is not None:
            setattr(viewer.dims, arg_name, arg_val)
    return viewer, added


@overload
def imshow(
    data: ArrayLike | Sequence[ArrayLike],
    *,
    channel_axis: None = ...,
    affine: npt.ArrayLike | Affine | None = ...,
    attenuation: float = ...,
    auto_contrast: bool = ...,
    axis_labels: Sequence[str] | None = ...,
    blending: str | None = ...,
    cache: bool = ...,
    colormap: ValidColormapArg | None = ...,
    contrast_limits: Sequence[float] | None = ...,
    custom_interpolation_kernel_2d: npt.ArrayLike | None = ...,
    depiction: str = ...,
    experimental_clipping_planes: ClippingPlanes | None = ...,
    gamma: float = ...,
    interpolation2d: InterpolationStr = ...,
    interpolation3d: InterpolationStr = ...,
    iso_threshold: float | None = ...,
    locked_data_level: int | None = ...,
    metadata: dict | None = ...,
    multiscale: bool | None = ...,
    name: str | None = ...,
    opacity: float = ...,
    plane: dict | SlicingPlane | None = ...,
    projection_mode: str = ...,
    rendering: str = ...,
    rgb: bool | None = ...,
    rgb_axis: int | None = ...,
    rotate: npt.ArrayLike | None = ...,
    scale: npt.ArrayLike | None = ...,
    shear: npt.ArrayLike | None = ...,
    translate: npt.ArrayLike | None = ...,
    units: UnitsLike = ...,
    visible: bool = ...,
    viewer: Viewer | None = ...,
    title: str = ...,
    ndisplay: Literal[2, 3] | None = ...,
    order: Sequence[int] | None = ...,
    show: bool = ...,
) -> tuple[Viewer, Image]: ...


@overload
def imshow(
    data: ArrayLike | Sequence[ArrayLike],
    *,
    channel_axis: int,
    affine: npt.ArrayLike | Affine | Sequence[Affine] | None = ...,
    attenuation: float | Sequence[float] = ...,
    auto_contrast: bool | Sequence[bool] = ...,
    axis_labels: Sequence[str] | Sequence[Sequence[str]] | None = ...,
    blending: str | Sequence[str] | None = ...,
    cache: bool | Sequence[bool] = ...,
    colormap: ValidColormapArg | Sequence[ValidColormapArg] | None = ...,
    contrast_limits: Sequence[float] | Sequence[Sequence[float]] | None = ...,
    custom_interpolation_kernel_2d: npt.ArrayLike | None = ...,
    depiction: str | Sequence[str] = ...,
    experimental_clipping_planes: ClippingPlanes
    | Sequence[ClippingPlanes]
    | None = ...,
    gamma: float | Sequence[float] = ...,
    interpolation2d: InterpolationStr | Sequence[InterpolationStr] = ...,
    interpolation3d: InterpolationStr | Sequence[InterpolationStr] = ...,
    iso_threshold: float | Sequence[float] | None = ...,
    locked_data_level: int | Sequence[int | None] | None = ...,
    metadata: dict | Sequence[dict] | None = ...,
    multiscale: bool | None = ...,
    name: str | Sequence[str] | None = ...,
    opacity: float | Sequence[float] = ...,
    plane: dict | SlicingPlane | Sequence[dict | SlicingPlane] | None = ...,
    projection_mode: str | Sequence[str] = ...,
    rendering: str | Sequence[str] = ...,
    rgb: bool | None = ...,
    rotate: npt.ArrayLike | None = ...,
    scale: npt.ArrayLike | None = ...,
    shear: npt.ArrayLike | None = ...,
    translate: npt.ArrayLike | None = ...,
    units: UnitsLike | Sequence[UnitsLike] = ...,
    visible: bool | Sequence[bool] = ...,
    viewer: Viewer | None = ...,
    title: str = ...,
    ndisplay: Literal[2, 3] | None = ...,
    order: Sequence[int] | None = ...,
    show: bool = ...,
) -> tuple[Viewer, tuple[Image, ...]]: ...


def imshow(
    data: ArrayLike | Sequence[ArrayLike],
    *,
    channel_axis: int | None = None,
    affine: npt.ArrayLike | Affine | Sequence[Affine] | None = None,
    attenuation: float | Sequence[float] = 0.05,
    auto_contrast: bool | Sequence[bool] = False,
    axis_labels: Sequence[str] | Sequence[Sequence[str]] | None = None,
    blending: str | Sequence[str] | None = None,
    cache: bool | Sequence[bool] = True,
    colormap: ValidColormapArg | Sequence[ValidColormapArg] | None = None,
    contrast_limits: Sequence[float] | Sequence[Sequence[float]] | None = None,
    custom_interpolation_kernel_2d: npt.ArrayLike | None = None,
    depiction: str | Sequence[str] = 'volume',
    experimental_clipping_planes: ClippingPlanes
    | Sequence[ClippingPlanes]
    | None = None,
    gamma: float | Sequence[float] = 1.0,
    interpolation2d: InterpolationStr | Sequence[InterpolationStr] = 'nearest',
    interpolation3d: InterpolationStr | Sequence[InterpolationStr] = 'linear',
    iso_threshold: float | Sequence[float] | None = None,
    locked_data_level: int | Sequence[int | None] | None = None,
    metadata: dict | Sequence[dict] | None = None,
    multiscale: bool | None = None,
    name: str | Sequence[str] | None = None,
    opacity: float | Sequence[float] = 1.0,
    plane: dict | SlicingPlane | Sequence[dict | SlicingPlane] | None = None,
    projection_mode: str | Sequence[str] = 'mean',
    rendering: str | Sequence[str] = 'mip',
    rgb: bool | None = None,
    rgb_axis: int | None = None,
    rotate: npt.ArrayLike | None = None,
    scale: npt.ArrayLike | None = None,
    shear: npt.ArrayLike | None = None,
    translate: npt.ArrayLike | None = None,
    units: UnitsLike | Sequence[UnitsLike] = None,
    visible: bool | Sequence[bool] = True,
    viewer: Viewer | None = None,
    title: str = 'napari',
    ndisplay: Literal[2, 3] | None = None,
    order: Sequence[int] | None = None,
    show: bool = True,
) -> tuple[Viewer, Image | tuple[Image, ...]]:
    """Load data into an Image layer and return the Viewer and Layer.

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
    auto_contrast : bool or list of bool
        Wether to automatically set contrast limits to the min and max of the
        currently viewed slice. If True, contrast limits will be updated
        whenever the slice changes.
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
    locked_data_level : int or list of int, optional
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
    plane : dict or SlicingPlane, or list of these
        Properties defining plane rendering in 3D. Properties are defined in
        data coordinates. Valid dictionary keys are
        {'position', 'normal', 'thickness', and 'enabled'}.
    projection_mode : str or list of str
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
    rgb_axis : int, optional
        Axis containing the three RGB or four RGBA components of one
        image. For example, use ``rgb_axis=0`` for shape ``(3, Y, X)``.
        The layer stores components on the last axis. Negative indices
        are supported. This implies ``rgb=True`` and cannot be combined
        with ``channel_axis``, which splits data into separate layers.

        .. versionadded:: 0.9.0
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
    visible : bool or list of bool
        Whether the layer visual is currently being displayed.
    viewer : Viewer object, optional, by default None.
    title : string, optional
        The title of the viewer window. By default 'napari'.
    ndisplay : {2, 3} or None, optional
        Number of displayed dimensions.
    order : tuple of int, optional
        Order in which dimensions are displayed where the last two or last
        three dimensions correspond to row x column or plane x row x column if
        ndisplay is 2 or 3. By default None
    axis_labels : list of str or list of list of str, optional
        Dimension names. With ``channel_axis``, one list per channel can be
        given. By default they are labeled with sequential numbers
    show : bool, optional
        Whether to show the viewer after instantiation. By default True.

    Returns
    -------
    viewer : napari.Viewer
        The created or passed viewer.
    layer(s) : napari.layers.Image or tuple of napari.layers.Image
        The added layer(s). (May be more than one if the ``channel_axis`` keyword
        argument is given.
    """

    return _make_viewer_then(
        'add_image',
        data,
        viewer=viewer,
        channel_axis=channel_axis,
        axis_labels=axis_labels,
        rgb=rgb,
        rgb_axis=rgb_axis,
        colormap=colormap,
        contrast_limits=contrast_limits,
        gamma=gamma,
        interpolation2d=interpolation2d,
        interpolation3d=interpolation3d,
        rendering=rendering,
        depiction=depiction,
        iso_threshold=iso_threshold,
        locked_data_level=locked_data_level,
        attenuation=attenuation,
        auto_contrast=auto_contrast,
        name=name,
        metadata=metadata,
        scale=scale,
        translate=translate,
        rotate=rotate,
        shear=shear,
        affine=affine,
        opacity=opacity,
        blending=blending,
        visible=visible,
        multiscale=multiscale,
        cache=cache,
        plane=plane,
        units=units,
        experimental_clipping_planes=experimental_clipping_planes,
        custom_interpolation_kernel_2d=custom_interpolation_kernel_2d,
        projection_mode=projection_mode,
        title=title,
        ndisplay=ndisplay,
        order=order,
        show=show,
    )
