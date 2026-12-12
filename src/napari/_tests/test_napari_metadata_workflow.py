"""End-to-end tests of napari with the napari-metadata plugin.

These tests open the plugin from the napari menu, like a user would, and
check that editing the metadata in the plugin updates the layer.
"""

import numpy as np
import pytest
from packaging.version import Version
from qtpy.QtCore import QEvent, QPropertyAnimation, Qt
from qtpy.QtWidgets import QApplication

napari_metadata = pytest.importorskip('napari_metadata', minversion='0.5.0')

WIDGET_COMMAND = 'napari-metadata.make_layer_metadata_qwidget'
WIDGET_NAME = 'Layer metadata (napari-metadata)'
VIEWER_WIDGET_COMMAND = 'napari-metadata.make_viewer_metadata_qwidget'
VIEWER_WIDGET_NAME = 'Viewer metadata (napari-metadata)'


@pytest.fixture
def metadata_plugin(npe2pm_):
    """Register the installed napari-metadata plugin.

    Plugins are not discovered automatically in the napari tests, so the
    plugin is registered explicitly, like the ``builtins`` fixture does.
    """
    with npe2pm_.tmp_plugin(package='napari-metadata') as plugin:
        yield plugin


def _open_metadata_widget(viewer, qtbot):
    """Open the napari-metadata widget from the Layers > Metadata menu."""
    metadata_menu = next(
        action.menu()
        for action in viewer.window.layers_menu.actions()
        if action.menu()
        and action.menu().objectName() == 'napari/layers/metadata'
    )
    metadata_menu.findAction(WIDGET_COMMAND).trigger()
    widget = viewer.window._wrapped_dock_widgets[WIDGET_NAME].inner_widget()
    # the plugin builds its content when it is shown
    qtbot.waitUntil(widget.isVisible)
    return widget


def _click_on_layer(viewer, layer, qtbot):
    """Click on a layer in the layer list, like a user."""
    layer_list = viewer.window._qt_viewer.layers
    # the layer list shows the last layer at the top
    row = len(viewer.layers) - 1 - viewer.layers.index(layer)
    index = layer_list.model().index(row, 0)
    qtbot.mouseClick(
        layer_list.viewport(),
        Qt.MouseButton.LeftButton,
        pos=layer_list.visualRect(index).center(),
    )


def _remove_layers(viewer):
    """Remove the layers and let Qt delete the plugin widgets.

    napari-metadata removes the widgets of a layer with ``deleteLater``,
    so the deletion has to be processed before the leak checks of
    ``make_napari_viewer``.
    """
    viewer.layers.clear()
    QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_edit_axis_labels_in_metadata_widget(
    metadata_plugin, make_napari_viewer, qtbot
):
    viewer = make_napari_viewer(show=True)
    layer = viewer.add_image(np.zeros((10, 20)), name='image')
    widget = _open_metadata_widget(viewer, qtbot)

    line_edits = widget._axis_metadata_instance._labels._line_edits
    assert [le.text() for le in line_edits] == list(layer.axis_labels)

    # type a new label for the first axis and press Enter, like a user
    line_edits[0].clear()
    qtbot.keyClicks(line_edits[0], 'y')
    qtbot.keyClick(line_edits[0], Qt.Key.Key_Return)

    assert layer.axis_labels[0] == 'y'
    _remove_layers(viewer)


def test_edit_scale_in_metadata_widget(
    metadata_plugin, make_napari_viewer, qtbot
):
    viewer = make_napari_viewer(show=True)
    layer = viewer.add_image(np.zeros((10, 20)), name='image')
    widget = _open_metadata_widget(viewer, qtbot)

    spinboxes = widget._axis_metadata_instance._scales._spinboxes
    assert [sb.value() for sb in spinboxes] == [1, 1]

    # type a new scale for the last axis and press Enter, like a user
    spinboxes[1].selectAll()
    qtbot.keyClicks(spinboxes[1], '3')
    qtbot.keyClick(spinboxes[1], Qt.Key.Key_Return)

    np.testing.assert_allclose(layer.scale, (1, 3))
    _remove_layers(viewer)


def test_edit_translate_in_metadata_widget(
    metadata_plugin, make_napari_viewer, qtbot
):
    viewer = make_napari_viewer(show=True)
    layer = viewer.add_image(np.zeros((10, 20)), name='image')
    widget = _open_metadata_widget(viewer, qtbot)

    spinboxes = widget._axis_metadata_instance._translations._spinboxes
    assert [sb.value() for sb in spinboxes] == [0, 0]

    # type a new translation for the first axis and press Enter, like a user
    spinboxes[0].selectAll()
    qtbot.keyClicks(spinboxes[0], '5')
    qtbot.keyClick(spinboxes[0], Qt.Key.Key_Return)

    np.testing.assert_allclose(layer.translate, (5, 0))
    _remove_layers(viewer)


def test_edit_units_in_metadata_widget(
    metadata_plugin, make_napari_viewer, qtbot
):
    viewer = make_napari_viewer(show=True)
    layer = viewer.add_image(np.zeros((10, 20)), name='image')
    widget = _open_metadata_widget(viewer, qtbot)

    # choose a unit in the list of the first axis with the keyboard,
    # like a user typing the first letters of the unit
    unit_combobox = widget._axis_metadata_instance._units._unit_comboboxes[0]
    unit_combobox.setFocus()
    qtbot.keyClicks(unit_combobox, 'micrometer')

    assert unit_combobox.currentText() == 'micrometer'
    assert str(layer.units[0]) == 'micrometer'
    _remove_layers(viewer)


def test_metadata_widget_follows_selected_layer(
    metadata_plugin, make_napari_viewer, qtbot
):
    viewer = make_napari_viewer(show=True)
    first = viewer.add_image(np.zeros((10, 20)), name='first')
    second = viewer.add_image(np.zeros((10, 20)), name='second')
    first.axis_labels = ('y', 'x')
    second.axis_labels = ('row', 'column')
    widget = _open_metadata_widget(viewer, qtbot)
    labels = widget._axis_metadata_instance._labels

    # the last added layer is selected
    assert labels.get_line_edit_values() == ('row', 'column')

    # clicking on the other layer in the layer list shows its metadata
    _click_on_layer(viewer, first, qtbot)
    assert viewer.layers.selection.active is first
    assert labels.get_line_edit_values() == ('y', 'x')
    _remove_layers(viewer)


def test_metadata_edit_only_changes_selected_layer(
    metadata_plugin, make_napari_viewer, qtbot
):
    viewer = make_napari_viewer(show=True)
    first = viewer.add_image(np.zeros((10, 20)), name='first')
    second = viewer.add_image(np.zeros((10, 20)), name='second')
    second_labels = tuple(second.axis_labels)
    widget = _open_metadata_widget(viewer, qtbot)

    _click_on_layer(viewer, first, qtbot)
    line_edits = widget._axis_metadata_instance._labels._line_edits
    line_edits[0].clear()
    qtbot.keyClicks(line_edits[0], 'y')
    qtbot.keyClick(line_edits[0], Qt.Key.Key_Return)

    assert first.axis_labels[0] == 'y'
    assert tuple(second.axis_labels) == second_labels
    _remove_layers(viewer)


@pytest.mark.xfail(
    Version(napari_metadata.__version__) <= Version('0.5.0'),
    reason='The Viewer metadata widget fails to open since napari 0.10.0, '
    'see napari/napari-metadata#172',
    strict=True,
)
def test_viewer_metadata_widget_opens_from_menu(
    metadata_plugin, make_napari_viewer, qtbot
):
    viewer = make_napari_viewer(show=True)
    viewer.add_image(np.zeros((10, 20)), name='image')

    plugin_menu = next(
        action.menu()
        for action in viewer.window.plugins_menu.actions()
        if action.menu()
        and action.menu().objectName() == 'napari/plugins/napari-metadata'
    )
    plugin_menu.findAction(VIEWER_WIDGET_COMMAND).trigger()

    widget = viewer.window._wrapped_dock_widgets[
        VIEWER_WIDGET_NAME
    ].inner_widget()
    qtbot.waitUntil(widget.isVisible)
    # let the animations of the widget switches finish before the checks
    # of ``make_napari_viewer``
    qtbot.waitUntil(
        lambda: all(
            animation.state() != QPropertyAnimation.State.Running
            for animation in widget.findChildren(QPropertyAnimation)
        )
    )
    _remove_layers(viewer)
