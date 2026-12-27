"""This module installs some napari-specific types in magicgui, if present.

magicgui is a package that allows users to create GUIs from python functions
https://magicgui.readthedocs.io/en/latest/

It offers a function ``register_type`` that allows developers to specify how
their custom classes or types should be converted into GUIs.  Then, when the
end-user annotates one of their function arguments with a type hint using one
of those custom classes, magicgui will know what to do with it.

Because of headless tests the tests for this module are
in napari/_tests/test_magicgui.py
"""

from __future__ import annotations

import weakref
from functools import cache, partial
from typing import (
    TYPE_CHECKING,
    Any,
    NewType,
    TypedDict,
    TypeVar,
    Union,
    get_args,
    get_origin,
)

import numpy as np
from magicgui.widgets import ComboBox, FunctionGui, Widget

from napari.utils._proxies import PublicOnlyProxy
from napari.utils.notifications import show_info

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from concurrent.futures import Future

    import pint
    from magicgui.widgets.bases import CategoricalWidget
    from qtpy.QtWidgets import QWidget
    from typing_extensions import TypeForm

    from napari._qt.qthreading import FunctionWorker
    from napari.components import ViewerModel
    from napari.layers import Layer
    from napari.types import LayerData, LayerDataTuple, _LayerData
    from napari.utils.events import Event
    from napari.viewer import Viewer

    # a plain union would reject Future[ImageData]
    _ResultT = TypeVar(
        '_ResultT',
        bound=_LayerData | LayerDataTuple | list[LayerDataTuple] | None,
    )

    class SpatialMeta(TypedDict):
        """Spatial information a new layer inherits from its source layers."""

        scale: np.ndarray[tuple[int], np.dtype[np.number]]
        translate: np.ndarray[tuple[int], np.dtype[np.number]]
        rotate: np.ndarray[tuple[int, int], np.dtype[np.floating]]
        shear: np.ndarray[tuple[int] | tuple[int, int], np.dtype[np.floating]]
        affine: np.ndarray[tuple[int, int], np.dtype[np.float64]]
        units: tuple[pint.Unit, ...]


def _get_layer_from_widget(gui: ComboBox, viewer: ViewerModel) -> Layer | None:
    """Retrieve layer used as input to function wrapped into magicgui .

    Parameters
    ----------
    gui : magicgui.widgets.ComboBox
        The instantiated ComboBox widget.
    viewer : ViewerModel
        The viewer holding the layers to look up.

    Returns
    -------
    Layer
        layer passed as input to the function wrapped into magicgui.

    """
    from napari.layers import Layer

    if isinstance(gui.value, Layer):
        return gui.value

    if gui.annotation is None or gui.annotation.__module__ != 'napari.types':
        return None

    layer_name = gui.current_choice[: -len(' (data)')]
    return viewer.layers[layer_name]


def _get_layers_from_widget(
    gui: FunctionGui, viewer: ViewerModel
) -> list[Layer]:
    """Retrieve layers used as input to function wrapped into magicgui .

    Parameters
    ----------
    gui : magicgui.widgets.FunctionGui
        The instantiated FunctionGui widget.
    viewer : ViewerModel
        The viewer holding the layers to look up.

    Returns
    -------
    list
        list of layers passed as input to the function wrapped into magicgui.

    """
    res = []
    for widg in gui:
        if isinstance(widg, ComboBox):
            layer = _get_layer_from_widget(widg, viewer)
            if layer is not None:
                res.append(layer)
    return res


def _get_spatial_from_layer(layer: Layer, ndim: int) -> SpatialMeta:
    axis = list(range(-ndim, 0))

    data2physical = layer._transforms['data2physical'].set_slice(axis)
    return {
        'scale': data2physical.scale,
        'translate': data2physical.translate,
        'rotate': data2physical.rotate,
        'shear': data2physical.shear,
        'affine': layer.affine.set_slice(axis).affine_matrix,
        'units': data2physical.units,
    }


def _compare_meta(meta1: SpatialMeta, meta2: SpatialMeta) -> bool:
    return (
        np.array_equal(meta1['scale'], meta2['scale'])
        and np.array_equal(meta1['translate'], meta2['translate'])
        and np.array_equal(meta1['rotate'], meta2['rotate'])
        and np.array_equal(meta1['shear'], meta2['shear'])
        and np.array_equal(meta1['affine'], meta2['affine'])
        and meta1['units'] == meta2['units']
    )


def _calc_affine_from_source_layers(
    data_ndim: int, source_layers: list[Layer]
) -> SpatialMeta | None:
    """Calculate affine information for provided data based on source layers.

    Parameters
    ----------
    data_ndim : int
        Dimensionality of the data to be added to the viewer.
    source_layers : list
        List of layers used to calculate affine information.

    Returns
    -------
    dict or None
        Dictionary with affine information, or None if it cannot be inherited.
    """
    lower_dim_layers = [
        layer.name for layer in source_layers if layer.ndim < data_ndim
    ]
    source_layers_ = [
        layer for layer in source_layers if layer.ndim >= data_ndim
    ]

    if lower_dim_layers:
        show_info(
            f'Cannot inherit spatial information like scale and translation from source layers with lower dimensionality. Layers {",".join(lower_dim_layers)} ignored.'
        )

    if not source_layers_:
        return None

    meta = _get_spatial_from_layer(source_layers_[0], data_ndim)

    for layer in source_layers_[1:]:
        local_meta = _get_spatial_from_layer(layer, data_ndim)
        if not _compare_meta(meta, local_meta):
            show_info(
                'Cannot inherit spatial information like scale and translation from source layers. New layers may need manual setting of spatial information.'
            )
            return None

    return meta


def _get_layer_name_from_annotation(
    annotation: TypeForm[_LayerData | None],
) -> str:
    if get_origin(annotation) is Union:
        args = get_args(annotation)
        if len(args) != 2 or args[1] is not type(None):
            # this case should be impossible, but we'll check anyway.
            raise TypeError(
                f'napari supports only Optional[<layer_data_type>], not {annotation}'
            )
        annotation = args[0]
    if not isinstance(annotation, NewType):  # pragma: no cover
        # this case should be impossible
        raise TypeError(
            f'napari supports only the napari.types layer data types, not {annotation}'
        )
    return annotation.__name__.replace('Data', '').lower()


def _get_ndim_from_data(data: _LayerData, layer_type_name: str) -> int:
    from napari.layers.image._image_utils import guess_rgb

    if layer_type_name == 'surface' and isinstance(data, tuple):
        # surface data is (vertices, faces, values)
        return data[0].shape[-1]
    array = data[0] if isinstance(data, (list, tuple)) else data

    if layer_type_name == 'labels':
        return array.ndim
    if layer_type_name == 'image':
        if guess_rgb(array.shape):
            return array.ndim - 1
        return array.ndim
    if layer_type_name == 'tracks':
        return array[0].shape[-1] - 1
    return array.shape[-1]


def add_layer_data_to_viewer(
    gui: FunctionGui,
    result: _LayerData | None,
    return_type: TypeForm[_LayerData | None],
) -> None:
    """Show a magicgui result in the viewer.

    This function will be called when a magicgui-decorated function has a
    return annotation of one of the `napari.types.<layer_name>Data` ... and
    will add the data in ``result`` to the viewer that contains the widget as
    the corresponding layer type.

    Parameters
    ----------
    gui : FunctionGui
        The instantiated MagicGui widget.  May or may not be docked in a
        dock widget.
    result : one of the `napari.types.<layer_name>Data` types, or None
        The result of the function call. For this function, this should be
        *just* the data part of the corresponding layer type.
    return_type : TypeForm
        The return annotation that was used in the decorated function.

    Examples
    --------
    This allows the user to do this, and add the result as a viewer Image.

    >>> @magicgui
    ... def make_layer() -> napari.types.ImageData:
    ...     return np.random.rand(256, 256)

    """
    from napari._qt._qapp_model.injection._qprocessors import (
        _add_layer_data_to_viewer,
    )

    if result is not None and (viewer := find_viewer_ancestor(gui)):
        meta: SpatialMeta | None = None
        if isinstance(gui, FunctionGui):
            layers = _get_layers_from_widget(gui, viewer)
            layer_type_name = _get_layer_name_from_annotation(return_type)
            data_ndim = _get_ndim_from_data(result, layer_type_name)
            meta = _calc_affine_from_source_layers(data_ndim, layers)

        _add_layer_data_to_viewer(
            result,
            return_type=return_type,
            viewer=viewer,
            layer_name=gui.result_name,
            source={'widget': gui},
            meta=meta,
        )


def add_layer_data_tuples_to_viewer(
    gui: FunctionGui,
    result: LayerData | list[LayerData],
    return_type: TypeForm[LayerDataTuple | list[LayerDataTuple]],
) -> None:
    """Show a magicgui result in the viewer.

    This function will be called when a magicgui-decorated function has a
    return annotation of one of the `napari.types.<layer_name>Data` ... and
    will add the data in ``result`` to the viewer that contains the widget as
    the corresponding layer type.

    Parameters
    ----------
    gui : FunctionGui
        The instantiated MagicGui widget.  May or may not be docked in a
        dock widget.
    result : LayerData or list of LayerData
        The result of the function call. For this function, this should be
        *just* the data part of the corresponding layer type.
    return_type : TypeForm
        The return annotation that was used in the decorated function.

    Examples
    --------
    This allows the user to do this, and add the result to the viewer

    >>> @magicgui
    ... def make_layer() -> napari.types.LayerDataTuple:
    ...     return (np.ones((10,10)), {'name': 'hi'})

    >>> @magicgui
    ... def make_layer() -> List[napari.types.LayerDataTuple]:
    ...     return [(np.ones((10,10)), {'name': 'hi'})]

    """
    from napari._qt._qapp_model.injection._qprocessors import (
        _add_layer_data_tuples_to_viewer,
    )

    if viewer := find_viewer_ancestor(gui):
        _add_layer_data_tuples_to_viewer(
            result, viewer=viewer, source={'widget': gui}
        )


def add_worker_data(
    widget: FunctionGui,
    worker: FunctionWorker[_ResultT],
    return_type: TypeForm[FunctionWorker[_ResultT]],
    _from_tuple: bool = True,
) -> None:
    """Handle a thread_worker object returned from a magicgui widget.

    This allows someone annotate their magicgui with a return type of
    `FunctionWorker[...]`, create a napari thread worker (e.g. with the
    ``@thread_worker`` decorator), then simply return the worker.  We will hook up
    the `returned` signal to the machinery to add the result of the
    long-running function to the viewer.

    Parameters
    ----------
    widget : FunctionGui
        The instantiated MagicGui widget.  May or may not be docked in a
        dock widget.
    worker : FunctionWorker
        An instance of `napari._qt.qthreading.FunctionWorker`, on worker.returned,
        the result will be added to the viewer.
    return_type : TypeForm
        The return annotation that was used in the decorated function.
    _from_tuple : bool, optional
        (only for internal use). True if the worker returns `LayerDataTuple`,
        False if it returns one of the `LayerData` types.

    Examples
    --------

    .. code-block:: python

        @magicgui
        def my_widget(...) -> FunctionWorker[ImageData]:

            @thread_worker
            def do_something_slowly(...) -> ImageData:
                ...

            return do_something_slowly(...)

    """

    cb = (
        add_layer_data_tuples_to_viewer
        if _from_tuple
        else add_layer_data_to_viewer
    )
    _return_type = get_args(return_type)[0]
    worker.signals.returned.connect(
        partial(cb, widget, return_type=_return_type)
    )


def add_future_data(
    gui: FunctionGui,
    future: Future[_ResultT],
    return_type: TypeForm[Future[_ResultT]],
    _from_tuple: bool = True,
) -> None:
    """Process a Future object from a magicgui widget.

    This function will be called when a magicgui-decorated function has a
    return annotation of one of the `napari.types.<layer_name>Data` ... and
    will add the data in ``result`` to the viewer that contains the widget as
    the corresponding layer type.

    Parameters
    ----------
    gui : FunctionGui
        The instantiated magicgui widget.  May or may not be docked in a
        dock widget.
    future : Future
        An instance of `concurrent.futures.Future` (or any third-party) object
        with the same interface, that provides `add_done_callback` and `result`
        methods.  When the future is `done()`, the `result()` will be added
        to the viewer.
    return_type : TypeForm
        The return annotation that was used in the decorated function.
    _from_tuple : bool, optional
        (only for internal use). True if the future returns `LayerDataTuple`,
        False if it returns one of the `LayerData` types.
    """
    from napari._qt._qapp_model.injection._qprocessors import _add_future_data

    viewer = find_viewer_ancestor(gui)
    if viewer is not None:
        _add_future_data(
            future,
            return_type=get_args(return_type)[0],
            _from_tuple=_from_tuple,
            viewer=viewer,
            source={'widget': gui},
        )


def find_viewer_ancestor(widget: Widget | QWidget) -> Viewer | None:
    """Return the closest parent Viewer of ``widget``.

    Parameters
    ----------
    widget : magicgui.widgets.Widget or QWidget
        A widget

    Returns
    -------
    viewer : napari.Viewer or None
        The viewer of the main window or dock widget that contains
        ``widget``, or None if ``widget`` has no such ancestor.
    """
    from napari._qt.qt_main_window import _QtMainWindow
    from napari._qt.widgets.qt_viewer_dock_widget import QtViewerDockWidget

    if isinstance(widget, Widget):
        parent = widget.native.parent()
    else:
        parent = widget.parent()

    while parent:
        if isinstance(parent, _QtMainWindow):
            return parent.viewer
        if isinstance(parent, QtViewerDockWidget):
            qt_window = parent._ref_qt_window()
            if qt_window is not None:
                return qt_window.viewer
        parent = parent.parent()
    return None


def proxy_viewer_ancestor(
    widget: Widget,
) -> PublicOnlyProxy[Viewer] | None:
    if viewer := find_viewer_ancestor(widget):
        return PublicOnlyProxy(viewer)
    return None


def get_layers(gui: CategoricalWidget) -> list[Layer]:
    """Retrieve layers matching gui.annotation, from the Viewer the gui is in.

    Parameters
    ----------
    gui : magicgui.widgets.Widget
        The instantiated MagicGui widget.  May or may not be docked in a
        dock widget.

    Returns
    -------
    tuple
        Tuple of layers of type ``gui.annotation``

    Examples
    --------
    This allows the user to do this, and get a dropdown box in their GUI
    that shows the available image layers.

    >>> @magicgui
    ... def get_layer_mean(layer: napari.layers.Image) -> float:
    ...     return layer.data.mean()

    """
    if viewer := find_viewer_ancestor(gui.native):
        return [x for x in viewer.layers if isinstance(x, gui.annotation)]
    return []


def get_layers_data(gui: CategoricalWidget) -> list[tuple[str, Any]]:
    """Retrieve layers matching gui.annotation, from the Viewer the gui is in.

    As opposed to `get_layers`, this function returns just `layer.data` rather
    than the full layer object.

    Parameters
    ----------
    gui : magicgui.widgets.Widget
        The instantiated MagicGui widget.  May or may not be docked in a
        dock widget.

    Returns
    -------
    list
        List of ``(name, layer.data)`` tuples from layers of type
        ``gui.annotation``

    Examples
    --------
    This allows the user to do this, and get a dropdown box in their GUI
    that shows the available image layers, but just get the data from the image
    as function input

    >>> @magicgui
    ... def get_layer_mean(data: napari.types.ImageData) -> float:
    ...     return data.mean()

    """
    from napari import layers

    if not (viewer := find_viewer_ancestor(gui.native)):
        return []

    layer_type_name = gui.annotation.__name__.replace('Data', '').title()
    layer_type = getattr(layers, layer_type_name)
    choices = []
    for layer in [x for x in viewer.layers if isinstance(x, layer_type)]:
        choice_key = f'{layer.name} (data)'
        choices.append((choice_key, layer.data))
        layer.events.data.connect(_make_choice_data_setter(gui, choice_key))

    return choices


@cache
def _make_choice_data_setter(
    gui: CategoricalWidget, choice_name: str
) -> Callable[[Event], None]:
    """Return a function that sets the ``data`` for ``choice_name`` in ``gui``.

    Note, using lru_cache here so that the **same** function object is returned
    if you call this twice for the same widget/choice_name combination. This is
    so that when we connect it above in `layer.events.data.connect()`, it will
    only get connected once (because ``.connect()`` will not add a specific callback
    more than once)
    """
    gui_ref = weakref.ref(gui)

    def setter(event: Event) -> None:
        _gui = gui_ref()
        if _gui is not None:
            _gui.set_choice(choice_name, event.value)

    return setter


def add_layer_to_viewer(
    gui: FunctionGui, result: Layer | None, return_type: type[Layer]
) -> None:
    """Show a magicgui result in the viewer.

    Parameters
    ----------
    gui : FunctionGui
        The instantiated MagicGui widget.  May or may not be docked in a
        dock widget.
    result : Layer or None
        The result of the function call.
    return_type : type
        The return annotation that was used in the decorated function.

    Examples
    --------
    This allows the user to do this, and add the resulting layer to the viewer.

    >>> @magicgui
    ... def make_layer() -> napari.layers.Image:
    ...     return napari.layers.Image(np.random.rand(64, 64))

    """
    add_layers_to_viewer(gui, [result], list[return_type])


def add_layers_to_viewer(
    gui: FunctionGui,
    result: Sequence[Layer | None],
    return_type: TypeForm[Sequence[Layer]],
) -> None:
    """Show a magicgui result in the viewer.

    Parameters
    ----------
    gui : FunctionGui
        The instantiated MagicGui widget.  May or may not be docked in a
        dock widget.
    result : sequence of Layer or None
        The result of the function call.
    return_type : TypeForm
        The return annotation that was used in the decorated function.

    Examples
    --------
    This allows the user to do this, and add the resulting layer to the viewer.

    >>> @magicgui
    ... def make_layer() -> List[napari.layers.Layer]:
    ...     return napari.layers.Image(np.random.rand(64, 64))

    """
    from napari._qt._qapp_model.injection._qprocessors import (
        _add_layer_to_viewer,
    )

    viewer = find_viewer_ancestor(gui)
    if not viewer:
        return

    for item in result:
        if item is not None:
            _add_layer_to_viewer(item, viewer=viewer, source={'widget': gui})
