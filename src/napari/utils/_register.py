from __future__ import annotations

import os
import sys
from inspect import Parameter, getdoc, signature
from typing import TYPE_CHECKING, Concatenate, ParamSpec, TypeVar, cast

from napari.utils.migrations import rename_argument
from napari.utils.misc import camel_to_snake

if TYPE_CHECKING:
    from collections.abc import Callable

    from napari.components import ViewerModel
    from napari.layers import Layer

P = ParamSpec('P')
L = TypeVar('L', bound='Layer')


tmpl_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), 'add_layer.py_tmpl'
)


with open(tmpl_path) as f:
    template = f.read()


def get_add_method_name(cls: Callable[P, L], name: str | None = None) -> str:
    """
    Get the name of the method used to add a layer to the viewer.

    If the class name starts with an underscore, the generated function is
    private too: ``_PrivateClass`` -> ``_add_private_class``. If ``name`` is
    given, its own leading underscore decides this instead.
    """
    if name is None:
        is_private = cls.__name__.startswith('_')
        name = camel_to_snake(cls.__name__.lstrip('_'))
    else:
        is_private = name.startswith('_')
        name = name.lstrip('_')

    if 'layer' in name:
        raise ValueError(f"name {name} should not include 'layer'")

    prefix = '_add_' if is_private else 'add_'
    return prefix + name


def create_add_method(
    cls: Callable[P, L], name: str | None = None, doc: str | None = None
) -> Callable[Concatenate[ViewerModel, P], L]:
    """
    Creates a method (such as `add_<layer>`) to add a layer to the viewer

    The functionality is inherited from the corresponding `<layer>` class.
    """
    cls_name = cls.__name__

    name = get_add_method_name(cls, name)

    if doc is None:
        # While the original class may have Attributes in its docstring, the
        # generated function should not have an Attributes section.
        # See https://numpydoc.readthedocs.io/en/latest/format.html#documenting-classes
        doc = getdoc(cls)
        start = doc.find('\n\nParameters\n----------\n')  # pyrefly: ignore [missing-attribute]
        end = doc.find('\n\nAttributes\n----------\n')  # pyrefly: ignore [missing-attribute]
        if end == -1:
            end = None
        if start > 0:
            doc = doc[start:end]  # pyrefly: ignore [unsupported-operation]

        n = 'n' if cls_name[0].lower() in 'aeiou' else ''
        doc = f'Add a{n} {cls_name} layer to the layer list. ' + doc  # pyrefly: ignore [unsupported-operation]
        doc += '\n\nReturns\n-------\n'
        doc += f'layer : :class:`napari.layers.{cls_name}`'
        doc += f'\n\tThe newly-created {cls_name.lower()} layer.'
        doc = doc.expandtabs(4)

    sig = signature(cls)
    additional_parameters = []
    if hasattr(cls.__init__, '_deprecated_constructor_args'):
        additional_parameters = [
            Parameter(
                name=arg,
                kind=Parameter.KEYWORD_ONLY,
                default=None,
            )
            for arg in cls.__init__._deprecated_constructor_args
        ]
    new_sig = sig.replace(
        parameters=[
            Parameter('self', Parameter.POSITIONAL_OR_KEYWORD),
            *list(sig.parameters.values()),
            *additional_parameters,
        ],
        # use the name, the full class path may not exist when exec runs
        return_annotation=cls_name,
    )

    src = template.format(
        name=name,
        signature=new_sig,
        cls_name=cls_name,
    )

    execdict = {cls_name: cls, 'napari': sys.modules.get('napari')}
    code = compile(src, filename=tmpl_path, mode='exec')
    exec(code, execdict)
    func = cast('Callable[Concatenate[ViewerModel, P], L]', execdict[name])

    func.__doc__ = doc
    func.__signature__ = sig.replace(  # pyrefly: ignore [missing-attribute]
        parameters=[
            Parameter('self', Parameter.POSITIONAL_OR_KEYWORD),
            *list(sig.parameters.values()),
        ],
        return_annotation=cls,
    )

    if hasattr(cls.__init__, '_rename_argument'):
        for (
            from_name,
            to_name,
            version,
            since_version,
        ) in cls.__init__._rename_argument:
            func = rename_argument(from_name, to_name, version, since_version)(
                func
            )

    return func
