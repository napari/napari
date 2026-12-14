import warnings
from copy import copy
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import numpy as np

from napari.layers.base import Layer, _LayerSlicingState
from napari.layers.style_mixin import StyledLayerMixin
from napari.layers.utils._slice_input import (
    _SliceInput,
    _ThickNDSlice,
)
from napari.layers.utils.color_encoding import (
    ColorEncoding,
    ConstantColorEncoding,
)
from napari.layers.utils.layer_utils import _FeatureTable
from napari.layers.utils.style_encoding import StyleCollection
from napari.layers.vectors._slice import (
    _VectorSliceRequest,
    _VectorSliceResponse,
)
from napari.layers.vectors._vector_utils import fix_data_vectors
from napari.layers.vectors._vectors_constants import (
    VectorsProjectionMode,
    VectorStyle,
)
from napari.types import LayerDataType
from napari.utils.events import Event
from napari.utils.events.custom_types import Array
from napari.utils.events.event import WarningEmitter
from napari.utils.events.migrations import deprecation_warning_event
from napari.utils.migrations import (
    add_deprecated_property,
    deprecated_constructor_arg_by_attr,
    rename_argument,
)

if TYPE_CHECKING:
    import pandas as pd

    from napari.components.dims import Dims

_OUT_SLICE_DISP_WARNING_MSG = (
    'out_of_slice_display is deprecated since 0.9.0 (superseded by projection_mode). '
    'To imitate the previous behaviour, use thick slices by right-clicking on the dims scroll bar '
    '(see https://napari.org/stable/guides/rendering.html#margins-and-thick-slicing). '
)


class Vectors(StyledLayerMixin, Layer):
    """
    Vectors layer renders lines onto the canvas.

    Parameters
    ----------
    data : (N, 2, D) or (N1, N2, ..., ND, D) array
        An (N, 2, D) array is interpreted as "coordinate-like" data and a
        list of N vectors with start point and projections of the vector in
        D dimensions. An (N1, N2, ..., ND, D) array is interpreted as
        "image-like" data where there is a length D vector of the
        projections at each pixel.
    affine : n-D array or napari.utils.transforms.Affine
        (N+1, N+1) affine transformation matrix in homogeneous coordinates.
        The first (N, N) entries correspond to a linear transform and
        the final column is a length N translation vector and a 1 or a napari
        `Affine` transform object. Applied as an extra transform on top of the
        provided scale, rotate, and shear values.
    axis_labels : tuple of str, optional
        Dimension names of the layer data.
        If not provided, axis_labels will be set to (..., '-2', '-1').
    blending : str
        One of a list of preset blending modes that determines how RGB and
        alpha values of the layer visual get mixed. Allowed values are
        {'opaque', 'translucent', and 'additive'}.
    cache : bool
        Whether slices of out-of-core datasets should be cached upon retrieval.
        Currently, this only applies to dask arrays.
    experimental_clipping_planes : list of dicts, list of ClippingPlane, or ClippingPlaneList
        Each dict defines a clipping plane in 3D in data coordinates.
        Valid dictionary keys are {'position', 'normal', and 'enabled'}.
        Values on the negative side of the normal are discarded if the plane is enabled.
    feature_defaults : dict[str, Any] or DataFrame
        The default value of each feature in a table with one row.
    features : dict[str, array-like] or DataFrame
        Features table where each row corresponds to a vector and each column
        is a feature.
    length : float
        Multiplicative factor on projections for length of all vectors.
    metadata : dict
        Layer metadata.
    name : str
        Name of the layer.
    ndim : int
        Number of dimensions for vectors. When data is not None, ndim must be D.
        An empty vectors layer can be instantiated with arbitrary ndim.
    opacity : float
        Opacity of the layer visual, between 0.0 and 1.0.
    projection_mode : str
        How data outside the viewed dimensions but inside the thick Dims slice will
        be projected onto the viewed dimenions.
    properties : dict {str: array (N,)}, DataFrame
        Properties for each vector. Each property should be an array of length N,
        where N is the number of vectors.
    property_choices : dict {str: array (N,)}
        possible values for each property.
    rotate : float, 3-tuple of float, or n-D array.
        If a float convert into a 2D rotation matrix using that value as an
        angle. If 3-tuple convert into a 3D rotation matrix, using a yaw,
        pitch, roll convention. Otherwise assume an nD rotation. Angles are
        assumed to be in degrees. They can be converted from radians with
        np.degrees if needed.
    scale : tuple of float
        Scale factors for the layer.
    shear : 1-D array or n-D array
        Either a vector of upper triangular values, or an nD shear matrix with
        ones along the main diagonal.
    style : dict, Vectors.Style
        Encoding of the color of the vectors, either constant, manual
        (one value per vector), or derived from features.
    translate : tuple of float
        Translation values for the layer.
    units : tuple of str or pint.Unit, optional
        Units of the layer data in world coordinates.
        If not provided, the default units are assumed to be pixels.

    vector_style : str
        One of a list of preset display modes that determines how vectors are displayed.
        Allowed values are {'line', 'triangle', and 'arrow'}.
    visible : bool
        Whether the layer visual is currently being displayed.
    width : float
        Width for all vectors in pixels.

    Attributes
    ----------
    data : (N, 2, D) array
        The start point and projections of N vectors in D dimensions.
    axis_labels : tuple of str
        Dimension names of the layer data.
    features : Dataframe-like
        Features table where each row corresponds to a vector and each column
        is a feature.
    feature_defaults : DataFrame-like
        Stores the default value of each feature in a table with one row.
    properties : dict {str: array (N,)}, DataFrame
        Properties for each vector. Each property should be an array of length N,
        where N is the number of vectors.
    color : (N, 4) array
        Color of each vector. Can be set to anything accepted by style.color,
        or to a feature name to color by.
    current_color : str
        Color of the next vector to be added or the currently selected
        vectors.
    width : float
        Width for all vectors in pixels.
    vector_style : VectorStyle
        Determines how vectors are displayed.

        * ``VectorStyle.LINE``:
            Vectors are displayed as lines.
        * ``VectorStyle.TRIANGLE``:
            Vectors are displayed as triangles.
        * ``VectorStyle.ARROW``:
            Vectors are displayed as arrows.
    length : float
        Multiplicative factor on projections for length of all vectors.
    style : Vectors.Style
        Encoding of the color of the vectors.
    colorbar : ColorBarOverlay
        Colorbar of the color encoding.
    units: tuple of pint.Unit
        Units of the layer data in world coordinates.

    Notes
    -----
    _view_data : (M, 2, 2) array
        The start point and projections of N vectors in 2D for vectors whose
        start point is in the currently viewed slice.
    _view_face_color : (M, 4) np.ndarray
        colors for the M in view vectors
    _view_indices : (1, M) array
        indices for the M in view vectors
    _view_alphas : (M,) or float
        relative opacity for the M in view vectors
    _property_choices : dict {str: array (N,)}
        Possible values for the properties in Vectors.properties.
    _max_vectors_thumbnail : int
        The maximum number of vectors that will ever be used to render the
        thumbnail. If more vectors are present then they are randomly
        subsampled.
    """

    _projectionclass = VectorsProjectionMode

    class Style(StyleCollection):
        color: ColorEncoding = ConstantColorEncoding(constant='red')

    # only kept until the deprecation of edge_color is done
    _legacy_channel_names: ClassVar[dict[str, str]] = {'color': 'edge_color'}

    _slicing_state: '_VectorsSlicingState'

    # The max number of vectors that will ever be used to render the thumbnail
    # If more vectors are present then they are randomly subsampled
    _max_vectors_thumbnail = 1024

    @rename_argument(
        from_name='edge_width',
        to_name='width',
        version='a future version',
        since_version='0.11.0',
    )
    @deprecated_constructor_arg_by_attr('out_of_slice_display')
    def __init__(
        self,
        data=None,
        *,
        affine=None,
        axis_labels=None,
        blending='translucent',
        cache=True,
        experimental_clipping_planes=None,
        feature_defaults=None,
        features=None,
        length=1,
        metadata=None,
        name=None,
        ndim=None,
        opacity=0.7,
        projection_mode='all',
        properties=None,
        property_choices=None,
        rotate=None,
        scale=None,
        shear=None,
        style=None,
        translate=None,
        units=None,
        vector_style='triangle',
        visible=True,
        width=1,
    ) -> None:
        if ndim is None and scale is not None:
            ndim = len(scale)

        data, ndim = fix_data_vectors(data, ndim)

        super().__init__(
            data,
            ndim,
            affine=affine,
            axis_labels=axis_labels,
            blending=blending,
            cache=cache,
            experimental_clipping_planes=experimental_clipping_planes,
            name=name,
            metadata=metadata,
            opacity=opacity,
            projection_mode=projection_mode,
            rotate=rotate,
            scale=scale,
            shear=shear,
            translate=translate,
            units=units,
            visible=visible,
        )

        # events for non-napari calculations
        self.events.add(
            length=Event,
            width=Event,
            vector_style=Event,
            properties=Event,
            out_of_slice_display=WarningEmitter(
                _OUT_SLICE_DISP_WARNING_MSG,
                FutureWarning,
                type_name='out_of_slice_display',
            ),
            features=Event,
            feature_defaults=Event,
        )
        # only kept until the deprecation of edge_width is done
        edge_width_event = deprecation_warning_event(
            'layer.events',
            'edge_width',
            'width',
            since_version='0.11.0',
            version='a future version',
        )
        self.events.width.connect(edge_width_event)
        self.events.add(edge_width=edge_width_event)

        # Save the vector style params
        self._vector_style = VectorStyle(vector_style)
        self._width = width

        self._length = float(length)

        self._data = data

        self._feature_table = _FeatureTable.from_layer(
            features=features,
            feature_defaults=feature_defaults,
            properties=properties,
            property_choices=property_choices,
            num_data=len(self.data),
        )

        if style is not None:
            self.style = style

        # now that everything is set up, make the layer visible (if set to visible)
        self.refresh()
        self.visible = visible

    @property
    def _view_data(
        self,
    ) -> np.ndarray[tuple[int, Literal[2], Literal[2]], np.dtype[np.floating]]:
        """(M, 2, 2) array: start point and projections of M vectors in 2D."""
        return self._slicing_state._view_data

    @property
    def _view_indices(
        self,
    ) -> np.ndarray[tuple[Literal[1], int], np.dtype[np.integer]]:
        """(1, M) array: indices for the M in view vectors."""
        return self._slicing_state._view_indices

    @property
    def _view_alphas(self) -> float | np.ndarray:
        """(M,) or float: relative opacity for the M in view vectors."""
        return self._slicing_state._view_alphas

    @property
    def data(self) -> np.ndarray:  # pyrefly: ignore [bad-override-param-name]
        """(N, 2, D) array: start point and projections of vectors."""
        return self._data

    @data.setter
    def data(self, vectors: np.ndarray) -> None:
        self._data, _ = fix_data_vectors(vectors, self.ndim)
        n_vectors = len(self.data)

        # Adjust the features and colors when the number of vectors has changed
        with self.events.blocker_all(), self.style.events.blocker_all():
            self._feature_table.resize(n_vectors)
            self.style._apply(self.features)

        self._update_dims()
        self.events.data(value=self.data)
        self._reset_editable()

    @property
    def features(self):
        """Dataframe-like features table.

        It is an implementation detail that this is a `pandas.DataFrame`. In the future,
        we will target the currently-in-development Data API dataframe protocol [1].
        This will enable us to use alternate libraries such as xarray or cuDF for
        additional features without breaking existing usage of this.

        If you need to specifically rely on the pandas API, please coerce this to a
        `pandas.DataFrame` using `features_to_pandas_dataframe`.

        References
        ----------
        .. [1]: https://data-apis.org/dataframe-protocol/latest/API.html
        """
        return self._feature_table.values

    @features.setter
    def features(
        self,
        features: 'dict[str, np.ndarray] | pd.DataFrame',
    ) -> None:
        self._feature_table.set_values(features, num_data=len(self.data))
        self.events.properties()
        self.events.features()

    @property
    def properties(self) -> dict[str, np.ndarray]:
        """dict {str: array (N,)}, DataFrame: Annotations for each point"""
        return self._feature_table.properties()

    @properties.setter
    def properties(self, properties: dict[str, Array]) -> None:
        self.features = properties

    @property
    def feature_defaults(self):
        """Dataframe-like with one row of feature default values.

        See `features` for more details on the type of this property.
        """
        return self._feature_table.defaults

    @feature_defaults.setter
    def feature_defaults(
        self, defaults: 'dict[str, Any] | pd.DataFrame'
    ) -> None:
        self._feature_table.set_defaults(defaults)
        self.events.feature_defaults()

    @property
    def property_choices(self) -> dict[str, np.ndarray]:
        return self._feature_table.choices()

    def _get_state(self) -> dict[str, Any]:
        """Get dictionary of layer state.

        Returns
        -------
        state : dict of str to Any
            Dictionary of layer state.
        """
        state = self._get_base_state()
        state.update(
            {
                'length': self.length,
                'width': self.width,
                'vector_style': self.vector_style,
                'style': self.style.model_dump(),
                'data': self.data,
                'properties': self.properties,
                'property_choices': self.property_choices,
                'ndim': self.ndim,
                'features': self.features,
                'feature_defaults': self.feature_defaults,
            }
        )
        return state

    def _get_ndim(self) -> int:
        """Determine number of dimensions of the layer."""
        return self.data.shape[2]

    @property
    def _extent_data(self) -> np.ndarray:
        """Extent of layer in data coordinates.

        Returns
        -------
        extent_data : array, shape (2, D)
        """
        if len(self.data) == 0:
            extrema = np.full((2, self.ndim), np.nan)
        else:
            # Convert from projections to endpoints using the current length
            data = copy(self.data)
            data[:, 1, :] = data[:, 0, :] + self.length * data[:, 1, :]
            maxs = np.max(data, axis=(0, 1))
            mins = np.min(data, axis=(0, 1))
            extrema = np.vstack([mins, maxs])
        return extrema

    @property
    def out_of_slice_display(self) -> bool:
        """bool: renders points slightly out of slice."""
        warnings.warn(
            _OUT_SLICE_DISP_WARNING_MSG,
            category=FutureWarning,
            stacklevel=2,
        )
        return self._projection_mode == VectorsProjectionMode.FADE

    @out_of_slice_display.setter
    def out_of_slice_display(self, out_of_slice_display: bool) -> None:
        if out_of_slice_display:
            warnings.warn(
                _OUT_SLICE_DISP_WARNING_MSG,
                category=FutureWarning,
                stacklevel=2,
            )
        old = self.projection_mode == VectorsProjectionMode.FADE
        self.projection_mode = (
            VectorsProjectionMode.FADE
            if out_of_slice_display
            else VectorsProjectionMode.ALL
        )
        new = self.projection_mode == VectorsProjectionMode.FADE
        if old != new:
            self.events.out_of_slice_display()

    @property
    def width(self) -> float:
        """float: Width for all vectors in pixels."""
        return self._width

    @width.setter
    def width(self, width: float) -> None:
        self._width = width

        self.events.width()
        self.refresh(extent=False)

    @property
    def vector_style(self) -> str:
        """Vectors display mode: Determines how vectors are displayed.

        VectorStyle.LINE
            Displays vectors as rectangular lines.
        VectorStyle.TRIANGLE
            Displays vectors as triangles.
        VectorStyle.ARROW
            Displays vectors as arrows.
        """
        return str(self._vector_style)

    @vector_style.setter
    def vector_style(self, vector_style: str) -> None:
        old_vector_style = self._vector_style
        self._vector_style = VectorStyle(vector_style)
        if self._vector_style != old_vector_style:
            self.events.vector_style()
            self.refresh(extent=False, thumbnail=False)

    @property
    def length(self) -> float:
        """float: Multiplicative factor for length of all vectors."""
        return self._length

    @length.setter
    def length(self, length: float) -> None:
        self._length = float(length)

        self.events.length()
        self.refresh()

    @property
    def colorbar(self):
        """The colorbar associated with this layer's color encoding."""
        return self._overlays['colorbar']

    @property
    def _view_face_color(self) -> np.ndarray:
        """(Mx4) np.ndarray : colors for the M in view triangles"""

        # Create as many colors as there are visible vectors.
        face_color = self._get_colors('color', self._view_indices)
        face_color[:, -1] *= self._view_alphas

        # Generally, several triangles are drawn for each vector,
        # so we need to duplicate the colors accordingly
        if self.vector_style == 'line':
            # Line vectors are drawn with 2 triangles
            face_color = np.repeat(face_color, 2, axis=0)

        elif self.vector_style == 'triangle':
            # Triangle vectors are drawn with 1 triangle
            pass  # No need to duplicate colors

        elif self.vector_style == 'arrow':
            # Arrow vectors are drawn with 3 triangles
            face_color = np.repeat(face_color, 3, axis=0)

        if self._slice_input.ndisplay == 3 and self.ndim > 2:
            face_color = np.vstack([face_color, face_color])

        return face_color

    def _set_view_slice(self):
        raise NotImplementedError

    def _update_thumbnail(self) -> None:
        """Update thumbnail with current vectors and colors."""
        # Set the default thumbnail to black, opacity 1
        colormapped = np.zeros(self._thumbnail_shape, dtype=np.uint8)
        colormapped[..., 3] = 1
        if len(self.data) == 0:
            self.thumbnail = colormapped
        else:
            # calculate min vals for the vertices and pad with 0.5
            # the offset is needed to ensure that the top left corner of the
            # vectors corresponds to the top left corner of the thumbnail
            de = self._extent_data
            offset = (
                np.array([de[0, d] for d in self._slice_input.displayed]) + 0.5
            )[-2:]
            # calculate range of values for the vertices and pad with 1
            # padding ensures the entire vector can be represented in the thumbnail
            # without getting clipped
            shape = np.ceil(
                [de[1, d] - de[0, d] + 1 for d in self._slice_input.displayed]
            ).astype(int)[-2:]
            zoom_factor = np.divide(self._thumbnail_shape[:2], shape).min()

            if self._view_data.shape[0] > self._max_vectors_thumbnail:
                thumbnail_indices = np.random.randint(
                    0, self._view_data.shape[0], self._max_vectors_thumbnail
                )
                vectors = copy(self._view_data[thumbnail_indices, :, -2:])
                thumbnail_color_indices = self._view_indices[thumbnail_indices]
            else:
                vectors = copy(self._view_data[:, :, -2:])
                thumbnail_color_indices = self._view_indices
            vectors[:, 1, :] = (
                vectors[:, 0, :] + vectors[:, 1, :] * self.length
            )
            downsampled = (vectors - offset) * zoom_factor
            downsampled = np.clip(
                downsampled, 0, np.subtract(self._thumbnail_shape[:2], 1)
            )
            edge_colors = self._get_colors('color', thumbnail_color_indices)
            for v, ec in zip(downsampled, edge_colors, strict=False):
                start = v[0]
                stop = v[1]
                step = int(np.ceil(np.max(abs(stop - start))))
                x_vals = np.linspace(start[0], stop[0], step)
                y_vals = np.linspace(start[1], stop[1], step)
                for x, y in zip(x_vals, y_vals, strict=False):
                    colormapped[int(x), int(y), :] = ec
            colormapped[..., 3] = (colormapped[..., 3] * self.opacity).astype(
                np.uint8
            )
            self.thumbnail = colormapped

    def _get_value(self, position) -> None:
        """Value of the data at a position in data coordinates.

        Parameters
        ----------
        position : tuple
            Position in data coordinates.

        Returns
        -------
        value : None
            Value of the data at the coord.
        """
        return

    def _get_layer_slicing_state(
        self, data: LayerDataType, cache: bool
    ) -> '_VectorsSlicingState':
        return _VectorsSlicingState(layer=self, data=data, cache=cache)


class _VectorsSlicingState(_LayerSlicingState):
    layer: Vectors

    def __init__(self, layer: Layer, data: LayerDataType, cache: bool) -> None:
        super().__init__(layer, data, cache)

        # Data containing vectors in the currently viewed slice
        self._view_data: np.ndarray[
            tuple[int, Literal[2], Literal[2]], np.dtype[np.floating]
        ] = np.empty((0, 2, 2))
        self._view_indices = np.array([], dtype=int)
        self._view_alphas: float | np.ndarray = 1.0

    def _set_view_slice(self) -> None:
        request = self._make_slice_request_internal(
            self.layer._slice_input, self.layer._data_slice
        )
        response = request()
        self._update_slice_response(response)

    def _make_slice_request(self, dims: 'Dims') -> _VectorSliceRequest:
        """Make a Vectors slice request based on the given dims and these data."""
        slice_input = self.make_slice_input(dims)
        # TODO: [see Image]
        #   For the existing sync slicing, slice_indices is passed through
        # to avoid some performance issues related to the evaluation of the
        # data-to-world transform and its inverse. Async slicing currently
        # absorbs these performance issues here, but we can likely improve
        # things either by caching the world-to-data transform on the layer
        # or by lazily evaluating it in the slice task itself.
        data_slice = self._slice_indices(slice_input, dims)
        return self._make_slice_request_internal(slice_input, data_slice)

    def _make_slice_request_internal(
        self, slice_input: _SliceInput, data_slice: _ThickNDSlice
    ) -> _VectorSliceRequest:
        return _VectorSliceRequest(
            slice_input=slice_input,
            data=self.layer.data,
            data_slice=data_slice,
            projection_mode=self.layer.projection_mode,  # pyrefly: ignore [bad-argument-type]
            length=self.layer.length,
        )

    def _update_slice_response(self, response: _VectorSliceResponse) -> None:
        """Handle a slicing response."""
        self._slice_input = response.slice_input
        indices = response.indices
        alphas = response.alphas

        disp = self._slice_input.displayed

        self._view_indices = indices
        self._view_alphas = alphas
        self._view_data = self.layer.data[np.ix_(list(indices), [0, 1], disp)]


# only kept until the deprecation of edge_width is done
add_deprecated_property(
    previous_name='edge_width', new_name='width', since_version='0.11.0'
)(Vectors)
