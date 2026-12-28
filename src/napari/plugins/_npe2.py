from __future__ import annotations

import os
from collections import defaultdict
from importlib import resources
from typing import (
    TYPE_CHECKING,
    Any,
    cast,
)

from app_model.types import SubmenuItem
from npe2 import io_utils, plugin_manager as pm
from npe2.manifest.contributions import MenuCommand, Submenu
from npe2.manifest.contributions._icon import Icon

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterator, Sequence

    from app_model import Action
    from npe2.manifest import PluginManifest
    from npe2.manifest.contributions import (
        CommandContribution,
        MenuItem,
        WriterContribution,
    )
    from npe2.plugin_manager import PluginName
    from npe2.types import LayerData, SampleDataCreator, WidgetCreator
    from qtpy.QtWidgets import QMenu

    from napari.layers import Layer
    from napari.types import PathLike, SampleDict


def read(
    paths: Sequence[PathLike], plugin: str | None = None, *, stack: bool
) -> tuple[list[LayerData], str]:
    """Try to return data for `path`, from reader plugins using a manifest."""

    assert stack is not None
    # npe2 still requires str paths at runtime; normalise Path here
    str_paths = [os.fspath(p) for p in paths]
    # the goal here would be to make read_get_reader of npe2 aware of "stack",
    # and not have this conditional here.
    # this would also allow the npe2-npe1 shim to do this transform as well
    npe1_path: str | list[str]
    if stack:
        npe1_path = str_paths
    else:
        assert len(str_paths) == 1
        npe1_path = str_paths[0]
    layer_data, reader = io_utils.read_get_reader(
        npe1_path, plugin_name=plugin
    )
    return layer_data, reader.plugin_name


def write_layers(
    path: PathLike,
    layers: list[Layer],
    plugin_name: str | None = None,
    writer: WriterContribution | None = None,
) -> tuple[list[str], str]:
    """
    Write layers to a file using an NPE2 plugin.

    Parameters
    ----------
    path : str or pathlib.Path
        The path (file, directory, url) to write.
    layers : list of Layers
        The layers to write.
    plugin_name : str, optional
        Name of the plugin to write data with. If None then all plugins
        corresponding to appropriate hook specification will be looped
        through to find the first one that can write the data.
    writer : WriterContribution, optional
        Writer contribution to use to write given layers, autodetect if None.

    Returns
    -------
    (written paths, writer name) as Tuple[List[str],str]

    written paths: List[str]
        Empty list when no plugin was found, otherwise a list of file paths,
        if any, that were written.
    writer name: str
        Name of the plugin selected to write the data.
    """
    # npe2 still requires str paths at runtime; normalise Path here
    path = os.fspath(path)
    layer_data = [layer.as_layer_data_tuple() for layer in layers]

    if writer is None:
        try:
            paths, writer = io_utils.write_get_writer(
                path=path,
                layer_data=layer_data,  # pyrefly: ignore [bad-argument-type]
                plugin_name=plugin_name,
            )
        except ValueError:
            return [], ''
        else:
            return paths, writer.plugin_name

    n = sum(ltc.max() for ltc in writer.layer_type_constraints())
    args = (path, *layer_data[0][:2]) if n <= 1 else (path, layer_data)
    res = writer.exec(args=args)
    if isinstance(
        res, str
    ):  # pragma: no cover # it shouldn't be... bad plugin.
        return [res], writer.plugin_name
    return res or [], writer.plugin_name


def get_widget_contribution(
    plugin_name: str, widget_name: str | None = None
) -> tuple[WidgetCreator, str, str, bool]:
    widgets_seen = set()
    if plugin_name not in pm.instance():
        msg = f'Plugin {plugin_name!r} not found.'
        raise KeyError(msg)
    for contrib in pm.iter_widgets():
        if contrib.plugin_name == plugin_name:
            if not widget_name or contrib.display_name == widget_name:
                return (
                    contrib.get_callable(),
                    contrib.display_name,
                    contrib.default_dock_area,
                    contrib.tabify,
                )
            widgets_seen.add(contrib.display_name)
    if widget_name and widgets_seen:
        msg = f'Plugin {plugin_name!r} does not provide a widget named {widget_name!r}. It does provide: {widgets_seen}'
        raise KeyError(msg)
    if not widgets_seen:
        msg = f'Plugin {plugin_name!r} does not provide any widgets.'
        raise KeyError(msg)
    raise RuntimeError(
        'Unreachable. Something went wrong with getting widget contributions.'
    )


def populate_qmenu(menu: QMenu, menu_key: str) -> None:
    """Populate `menu` from a `menu_key` offering in the manifest."""
    # TODO: declare somewhere what menu_keys are valid.

    def _wrap(cmd_: CommandContribution) -> Callable[..., None]:
        def _wrapped(*args: Any) -> None:
            cmd_.exec(args=args)

        return _wrapped

    for item in pm.iter_menu(menu_key):
        if isinstance(item, Submenu):
            subm_contrib = pm.get_submenu(item.submenu)
            subm = menu.addMenu(subm_contrib.label)
            assert subm is not None
            populate_qmenu(subm, subm_contrib.id)
        else:
            cmd = pm.get_command(item.command)
            action = menu.addAction(cmd.title)
            assert action is not None
            action.triggered.connect(_wrap(cmd))


def file_extensions_string_for_layers(
    layers: Sequence[Layer],
) -> tuple[str | None, list[WriterContribution]]:
    """Create extensions string using npe2.

    When npe2 can be imported, returns an extension string and the list
    of corresponding writers. Otherwise returns (None,[]).

    The extension string is a ";;" delimeted string of entries. Each entry
    has a brief description of the file type and a list of extensions. For
    example:

        "Images (*.png *.jpg *.tif);;All Files (*.*)"

    The writers, when provided, are the
    `npe2.manifest.io.WriterContribution` objects. There is one writer per
    entry in the extension string.
    """

    layer_types = [layer._type_string for layer in layers]
    writers = list(pm.iter_compatible_writers(layer_types))

    def _items() -> Generator[tuple[str, list[str]], None, None]:
        """Lookup the command name and its supported extensions."""
        for writer in writers:
            name = pm.get_manifest(writer.command).display_name
            title = (
                f'{name} {writer.display_name}'
                if writer.display_name
                else name
            )
            yield title, writer.filename_extensions

    # extension strings are in the format:
    #   "<name> (*<ext1> *<ext2> *<ext3>);;+"

    def _fmt_exts(es: list[str]) -> str:
        return ' '.join(f'*{e}' for e in es if e) if es else '*.*'

    return (
        ';;'.join(f'{name} ({_fmt_exts(exts)})' for name, exts in _items()),
        writers,
    )


def get_readers(path: PathLike | None = None) -> dict[str, str]:
    """Get valid reader plugin_name:display_name mapping given path.

    Iterate through compatible readers for the given path and return
    dictionary of plugin_name to display_name for each reader. If
    path is not given, return all readers.

    Parameters
    ----------
    path : str or pathlib.Path
        path for which to find compatible readers

    Returns
    -------
    Dict[str, str]
        Dictionary of plugin_name to display name
    """

    if path:
        # npe2 still requires str paths at runtime; normalise Path here
        path = os.fspath(path)
        return {
            reader.plugin_name: pm.get_manifest(reader.command).display_name
            for reader in pm.iter_compatible_readers([path])
        }
    return {
        mf.name: mf.display_name
        for mf in pm.iter_manifests()
        if mf.contributions.readers
    }


def iter_manifests(
    disabled: bool | None = None,
) -> Iterator[PluginManifest]:
    yield from pm.iter_manifests(disabled=disabled)


def widget_iterator() -> Iterator[tuple[str, tuple[str, Sequence[str]]]]:
    # eg ('dock', ('my_plugin', ('My widget', MyWidget)))
    wdgs: defaultdict[str, list[str]] = defaultdict(list)
    for wdg_contrib in pm.iter_widgets():
        wdgs[wdg_contrib.plugin_name].append(wdg_contrib.display_name)
    return (('dock', x) for x in wdgs.items())


def sample_iterator() -> Iterator[tuple[str, dict[str, SampleDict]]]:
    return (
        (
            # use display_name for user facing display
            plugin_name,
            {
                c.key: {'data': c.open, 'display_name': c.display_name}
                for c in contribs
            },
        )
        for plugin_name, contribs in pm.iter_sample_data()
    )


def get_sample_data(
    plugin: str, sample: str
) -> tuple[SampleDataCreator | None, list[tuple[str, str]]]:
    """Get sample data opener from npe2.

    Parameters
    ----------
    plugin : str
        name of a plugin providing a sample
    sample : str
        name of the sample

    Returns
    -------
    tuple
        - first item is a data "opener": a callable that returns an iterable of
          layer data, or None, if none found.
        - second item is a list of available samples (plugin_name, sample_name)
          if no data opener is found.
    """
    avail: list[tuple[str, str]] = []
    for plugin_name, contribs in pm.iter_sample_data():
        for contrib in contribs:
            if plugin_name == plugin and contrib.key == sample:
                return contrib.open, []
            avail.append((plugin_name, contrib.key))
    return None, avail


def index_npe1_adapters() -> None:
    """Tell npe2 to import and index any discovered npe1 plugins."""
    pm.index_npe1_adapters()


def on_plugin_enablement_change(enabled: set[str], disabled: set[str]) -> None:
    """Callback when any npe2 plugins are enabled or disabled.

    'Disabled' means the plugin remains installed, but it cannot be activated,
    and its contributions will not be indexed
    """
    from napari.settings import get_settings

    plugin_settings = get_settings().plugins
    to_disable = set(plugin_settings.disabled_plugins)
    to_disable.difference_update(enabled)
    to_disable.update(disabled)
    plugin_settings.disabled_plugins = to_disable

    for plugin_name in enabled:
        # technically, you can enable (i.e. "undisable") a plugin that isn't
        # currently registered/available.  So we check to make sure this is
        # actually a registered plugin.
        if plugin_name in pm.instance():
            _register_manifest_actions(pm.get_manifest(plugin_name))
            _safe_register_qt_actions(pm.get_manifest(plugin_name))


def on_plugins_registered(manifests: set[PluginManifest]) -> None:
    """Callback when any npe2 plugins are registered.

    'Registered' means that a manifest has been provided or discovered.
    """
    sorted_manifests = sorted(
        manifests,
        key=lambda mf: mf.display_name if mf.display_name else mf.name,
    )
    for mf in sorted_manifests:
        if not pm.is_disabled(mf.name):
            _register_manifest_actions(mf)
            _safe_register_qt_actions(mf)


def _register_manifest_actions(mf: PluginManifest) -> None:
    """Gather and register actions from a manifest.

    This is called when a plugin is registered or enabled and it adds the
    plugin's menus and submenus to the app model registry.
    """
    from napari._app_model import get_app_model

    app = get_app_model()
    actions, submenus = _npe2_manifest_to_actions(mf)

    context = pm.get_context(cast('PluginName', mf.name))

    # Register and connect dispose callback to plugin deactivate ('unregistered') event
    if actions:
        context.register_disposable(app.register_actions(actions))
    if submenus:
        context.register_disposable(app.menus.append_menu_items(submenus))


def _safe_register_qt_actions(mf: PluginManifest) -> None:
    """Register samples and widget `Actions` if Qt available."""
    try:
        from napari._qt._qplugins import _register_qt_actions
    except ImportError:  # pragma: no cover
        # if no Qt bindings are installed (PyQt/PySide), then trying to import
        # qtpy will raise an ImportError, *not* a ModuleNotFoundError
        pass
    else:
        _register_qt_actions(mf)


def _npe2_manifest_to_actions(
    mf: PluginManifest,
) -> tuple[list[Action], list[tuple[str, SubmenuItem]]]:
    """Gather actions and submenus from a npe2 manifest, export app_model types."""
    from app_model.types import Action, MenuRule

    from napari._app_model.constants._menus import is_menu_contributable

    menu_cmds: defaultdict[str, list[MenuRule]] = defaultdict(list)
    submenus: list[tuple[str, SubmenuItem]] = []
    for menu_id, items in mf.contributions.menus.items():
        if is_menu_contributable(menu_id):
            for item in items:
                if isinstance(item, MenuCommand):
                    rule = MenuRule(id=menu_id, **_when_group_order(item))
                    menu_cmds[item.command].append(rule)
                else:
                    subitem = _npe2_submenu_to_app_model(item)
                    submenus.append((menu_id, subitem))

    # Filter sample data commands (not URIs) as they are registered via
    # `_safe_register_qt_actions`
    sample_data_ids = {
        contrib.command
        for contrib in mf.contributions.sample_data or ()
        if hasattr(contrib, 'command')
    }
    # Filter widgets as are registered via `_safe_register_qt_actions`
    widget_ids = {widget.command for widget in mf.contributions.widgets or ()}
    # Readers and writers need a path and data, which the palette can't give
    io_ids = {
        contrib.command
        for contrib in [
            *(mf.contributions.readers or ()),
            *(mf.contributions.writers or ()),
        ]
    }

    # Register the other commands as `Actions`, most of them in the palette
    actions: list[Action] = []
    for cmd in mf.contributions.commands or ():
        if cmd.id not in sample_data_ids | widget_ids:
            actions.append(
                Action(
                    id=cmd.id,
                    title=f'{cmd.title} ({mf.display_name})',
                    category=cmd.category,
                    tooltip=cmd.short_title or cmd.title,
                    icon=_get_and_validate_icon(cmd.icon or mf.icon),
                    enablement=cmd.enablement,
                    callback=cmd.python_name or '',
                    menus=menu_cmds.get(cmd.id),
                    keybindings=[],
                    palette=cmd.id not in io_ids,
                )
            )

    return actions, submenus


def _when_group_order(
    menu_item: MenuItem,
) -> dict:
    """Extract when/group/order from an npe2 Submenu or MenuCommand."""
    group, _, _order = (menu_item.group or '').partition('@')
    try:
        order: float | None = float(_order)
    except ValueError:
        order = None
    return {'when': menu_item.when, 'group': group or None, 'order': order}


def _npe2_submenu_to_app_model(subm: Submenu) -> SubmenuItem:
    """Convert a npe2 submenu contribution to an app_model SubmenuItem."""
    contrib = pm.get_submenu(subm.submenu)
    return SubmenuItem(
        submenu=contrib.id,
        title=contrib.label,
        icon=contrib.icon,
        **_when_group_order(subm),
        # enablement= ??  npe2 doesn't have this, but app_model does
    )


def _validate_icon_string(icon: str) -> str | None:
    if len(parts := icon.split(':')) == 2:
        # fully qualified python name or fonticon name
        try:
            with resources.path(parts[0], parts[1]) as icon_path:
                return f'file:/{icon_path}'
        except ModuleNotFoundError:
            # probably fonticon name, leave it as is
            return icon
    return None


def _get_and_validate_icon(
    icon: str | Icon | None,
) -> dict[str, str | None] | None:
    if isinstance(icon, str):
        # just pass dark and it will be used for the rest
        return {'dark': _validate_icon_string(icon)}
    if isinstance(icon, Icon):
        return {k: _validate_icon_string(v) for k, v in dict(icon).items()}
    return None
