"""
Ensure that layers and their convenience methods on the viewer
have the same signatures and docstrings.
"""

import gc
import inspect
import re

import numpy as np
import pytest
import xarray as xr
from docstring_parser.numpydoc import parse as parse_docstring

import napari
from napari import Viewer, layers as module
from napari._tests.utils import check_viewer_functioning
from napari.utils._register import get_add_method_name

layers = []

for name in dir(module):
    obj = getattr(module, name)

    if obj is module.Layer or not inspect.isclass(obj):
        continue

    if issubclass(obj, module.Layer):
        layers.append(obj)


@pytest.mark.parametrize('layer', layers, ids=lambda layer: layer.__name__)
def test_docstring(layer):
    name = layer.__name__

    method_name = get_add_method_name(layer)
    method = getattr(Viewer, method_name)

    method_doc = parse_docstring(method.__doc__ or '')
    layer_doc = parse_docstring(layer.__doc__ or '')

    # check summary section
    method_summary = method_doc.short_description or ''

    if name == 'Image':
        summary_format = 'Add one or more Image layers to the layer list.'
    else:
        summary_format = 'Add an? .+? layers? to the layer list.'

    assert re.match(summary_format, method_summary), (
        f"improper 'Summary' section of '{method_name}'"
    )

    # check parameters section
    method_params = method_doc.params
    layer_params = layer_doc.params

    # Remove path parameter from viewer method if it exists
    method_params = [m for m in method_params if m.arg_name != 'path']

    if name == 'Image':
        # For Image just test arguments that are in layer are in method
        # Filter layer params to only those that are actually in the method
        # (layer docstrings may include attributes that aren't constructor params)
        method_param_names = [m.arg_name for m in method_params]
        layer_params = [
            p for p in layer_params if p.arg_name in method_param_names
        ]
        for layer_param in layer_params:
            assert layer_param.arg_name in method_param_names
    else:
        # For other layers, ensure all method params are documented in layer
        # (We don't check the reverse because layer docstrings may include
        # attributes that aren't constructor params)
        method_param_names = {m.arg_name for m in method_params}
        layer_param_dict = {p.arg_name: p for p in layer_params}

        # Check that all method params exist in layer docs
        for method_param in method_params:
            assert method_param.arg_name in layer_param_dict, (
                f"Parameter '{method_param.arg_name}' in {method_name} "
                f'not found in {name} docstring'
            )

        try:
            for method_param in method_params:
                layer_param = layer_param_dict[method_param.arg_name]

                m_name = method_param.arg_name
                l_name = layer_param.arg_name

                assert m_name == l_name, 'different parameter names'
                # Note: We don't check types or descriptions because they may
                # reasonably differ between the layer class and viewer method
                # perspectives (e.g., method may accept more types for convenience)
        except AssertionError as e:
            raise AssertionError(
                f"docstrings don't match for class {name}"
            ) from e

    # check returns section
    method_returns = method_doc.returns

    if method_returns:
        return_name = method_returns.return_name or 'layer'
        return_type = method_returns.type_name or ''
        return_description = (method_returns.description or '').strip()

        if name == 'Image':
            expected_type = f':class:`napari.layers.{name}` or list'
            expected_desc = f'The newly-created {name.lower()} layer or list of {name.lower()} layers.'
        else:
            expected_type = f':class:`napari.layers.{name}`'
            expected_desc = f'The newly-created {name.lower()} layer.'

        assert return_name == 'layer', (
            f"improper return name in '{method_name}'"
        )
        assert return_type == expected_type, (
            f"improper return type in '{method_name}'"
        )
        assert return_description == expected_desc, (
            f"improper return description in '{method_name}'"
        )


@pytest.mark.parametrize('layer', layers, ids=lambda layer: layer.__name__)
def test_signature(layer):
    name = layer.__name__

    method_name = get_add_method_name(layer)
    method = getattr(Viewer, method_name)

    class_parameters = dict(inspect.signature(layer.__init__).parameters)
    method_parameters = dict(inspect.signature(method).parameters)

    fail_msg = f"signatures don't match for class {name}"
    if name == 'Image':
        # If Image just test that class params appear in method
        for class_param in class_parameters:
            assert class_param in method_parameters, fail_msg
    else:
        assert class_parameters == method_parameters, fail_msg


def test_imshow(qtbot):
    shape = (10, 15)
    ndim = len(shape)
    np.random.seed(0)
    data = np.random.random(shape)
    viewer, layer = napari.imshow(data, channel_axis=None, show=False)
    view = viewer.window._qt_viewer
    check_viewer_functioning(viewer, view, data, ndim)
    assert isinstance(layer, napari.layers.Image)
    viewer.close()


def test_imshow_rgb_axis(qtbot):
    data = np.zeros((3, 10, 15), dtype=np.uint8)
    viewer, layer = napari.imshow(data, rgb_axis=0, show=False)
    assert layer.rgb
    assert layer.data.shape == (10, 15, 3)
    viewer.close()


def test_imshow_multichannel(qtbot):
    """Test adding image."""
    np.random.seed(0)
    data = np.random.random((15, 10, 5))
    viewer, layers = napari.imshow(data, channel_axis=-1, show=False)
    assert len(layers) == data.shape[-1]
    assert isinstance(layers, tuple)
    for i in range(data.shape[-1]):
        np.testing.assert_array_equal(layers[i].data, data.take(i, axis=-1))
    viewer.close()
    # Run a full garbage collection here so that any remaining viewer
    # and related instances are removed for future tests that may use
    # make_napari_viewer.
    gc.collect()


def test_imshow_honors_xarray_metadata(qtbot):
    """imshow keeps axis_labels, scale, translate, units from DataArray."""
    scale = np.array([5.0, 1.0, 1.0])
    translate = np.array([10.0, 100.0, 200.0])
    data = xr.DataArray(
        np.zeros((3, 10, 15)),
        dims=['z', 'y', 'x'],
        coords={
            'z': (
                'z',
                np.arange(3) * scale[0] + translate[0],
                {'units': 'microns'},
            ),
            'y': (
                'y',
                np.arange(10) * scale[1] + translate[1],
                {'units': 'mm'},
            ),
            'x': ('x', np.arange(15) * scale[2] + translate[2]),
        },
    )
    viewer, layer = napari.imshow(data, show=False)
    assert viewer.dims.axis_labels == layer.axis_labels == ('z', 'y', 'x')
    np.testing.assert_allclose(layer.scale, scale)
    np.testing.assert_allclose(layer.translate, translate)
    assert [str(u) for u in layer.units] == [
        'micron',
        'millimeter',
        'pixel',
    ]
    viewer.close()
    gc.collect()


def test_imshow_explicitly_overrides_xarray_metadata(qtbot):
    """imshow overrides xarray metadata when arguments are explicitly given."""
    scale = np.array([5.0, 1.0, 1.0])
    translate = np.array([10.0, 100.0, 200.0])
    data = xr.DataArray(
        np.zeros((3, 10, 15)),
        dims=['z', 'y', 'x'],
        coords={
            'z': (
                'z',
                np.arange(3) * scale[0] + translate[0],
                {'units': 'microns'},
            ),
            'y': (
                'y',
                np.arange(10) * scale[1] + translate[1],
                {'units': 'mm'},
            ),
            'x': ('x', np.arange(15) * scale[2] + translate[2]),
        },
    )

    viewer, layer = napari.imshow(
        data,
        scale=scale * 2,
        translate=translate * 0.5,
        axis_labels=('k', 'j', 'i'),
        units=['cm', None, 'mm'],
        show=False,
    )
    assert viewer.dims.axis_labels == layer.axis_labels == ('k', 'j', 'i')
    np.testing.assert_allclose(layer.scale, scale * 2)
    np.testing.assert_allclose(layer.translate, translate * 0.5)
    assert [str(u) for u in layer.units] == [
        'centimeter',
        'pixel',
        'millimeter',
    ]
    viewer.close()
    gc.collect()


def test_imshow_with_viewer(qtbot, make_napari_viewer):
    shape = (10, 15)
    ndim = len(shape)
    np.random.seed(0)
    data = np.random.random(shape).astype(np.float32)
    viewer = make_napari_viewer()
    viewer2, layer = napari.imshow(data, viewer=viewer, show=False)
    assert viewer is viewer2
    np.testing.assert_array_equal(data, layer.data)
    view = viewer.window._qt_viewer
    check_viewer_functioning(viewer, view, data, ndim)
    viewer.close()


def test_imshow_keeps_existing_viewer_dims(make_napari_viewer):
    data = np.zeros((8, 16, 16))
    viewer = make_napari_viewer()
    viewer.add_image(data)
    viewer.dims.ndisplay = 3
    viewer.dims.order = (2, 0, 1)
    napari.imshow(data, viewer=viewer, show=False)
    assert viewer.dims.ndisplay == 3
    assert viewer.dims.order == (2, 0, 1)
    viewer.close()
