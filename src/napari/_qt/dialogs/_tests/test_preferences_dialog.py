import sys

import numpy.testing as npt
import pytest
from pydantic import BaseModel
from qtpy.QtCore import QEvent, QPoint, Qt
from qtpy.QtGui import QKeyEvent
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QApplication

from napari._pydantic_util import get_inner_type
from napari._qt.dialogs.preferences_dialog import (
    PreferencesDialog,
    QMessageBox,
)
from napari._tests.utils import skip_local_focus, skip_on_mac_ci
from napari._vendor.qt_json_builder.qt_jsonschema_form import WidgetBuilder
from napari._vendor.qt_json_builder.qt_jsonschema_form.widgets import (
    EnumSchemaWidget,
    FontSizeSchemaWidget,
    HighlightPreviewWidget,
    HorizontalObjectSchemaWidget,
)
from napari.settings import NapariSettings, get_plugin_settings, get_settings
from napari.settings._constants import BrushSizeOnMouseModifiers, LabelDTypes
from napari.settings._plugin_config_generator import (
    plugin_configuration_generator,
)
from napari.utils.interactions import Shortcut
from napari.utils.key_bindings import KeyBinding

PLUGIN_NAME = 'my-plugin'  # this matches the sample_manifest


@pytest.fixture
def pref(qtbot):
    dlg = PreferencesDialog()
    qtbot.addWidget(dlg)
    # check settings default values and change them for later checks
    settings = get_settings()
    # change theme setting (default `dark`)
    assert settings.appearance.theme == 'dark'
    dlg._settings.appearance.theme = 'light'
    assert get_settings().appearance.theme == 'light'
    # change highlight setting related value (default thickness `1`)
    assert get_settings().appearance.highlight.highlight_thickness == 1
    dlg._settings.appearance.highlight.highlight_thickness = 5
    assert get_settings().appearance.highlight.highlight_thickness == 5
    # change `napari:toggle_selected_visibility` shortcut/keybinding (default keybinding `V`)
    # a copy of the initial `shortcuts` dictionary needs to be done since, to trigger an
    # event update from the `ShortcutsSettings` model, the whole `shortcuts` dictionary
    # needs to be reassigned.
    assert dlg._settings.shortcuts.shortcuts[
        'napari:toggle_selected_visibility'
    ] == [KeyBinding.from_str('V')]
    shortcuts = dlg._settings.shortcuts.shortcuts.copy()
    shortcuts['napari:toggle_selected_visibility'] = [KeyBinding.from_str('U')]
    dlg._settings.shortcuts.shortcuts = shortcuts
    assert dlg._settings.shortcuts.shortcuts[
        'napari:toggle_selected_visibility'
    ] == [KeyBinding.from_str('U')]
    return dlg


def test_prefdialog_populated(pref):
    subfields = filter(
        lambda f: (
            isinstance(ff := get_inner_type(f.annotation), type)
            and issubclass(ff, BaseModel)
        ),
        NapariSettings.model_fields.values(),
    )
    # one page per napari setting, plus a separator page, plus one page
    # per plugin that contributes a configuration
    number_of_plugins = len(plugin_configuration_generator())
    assert pref._stack.count() == len(list(subfields)) + number_of_plugins + 1


def test_add_plugin(mock_pm, pref):
    assert len(get_plugin_settings()) == len(
        plugin_configuration_generator(mock_pm)
    )

    with pytest.raises(KeyError):
        get_plugin_settings('random-plugin')

    get_plugin_settings('my-plugin')
    pref._rebuild_dialog()


def test_plugin_settings_restored_on_cancel(mock_pm, pref):
    settings = get_plugin_settings('my-plugin')
    pref._rebuild_dialog()  # snapshot plugin settings (defaults)

    settings.reader.lazy = True
    assert settings.reader.lazy is True

    pref.reject()

    # Cancel reverts plugin settings, like it reverts napari's own settings
    assert settings.reader.lazy is False


def test_plugin_settings_saved_on_accept(mock_pm, pref, qtbot):
    settings = get_plugin_settings('my-plugin')
    settings.reader.lazy = True

    with qtbot.waitSignal(pref.finished):
        pref.accept()

    # OK persists plugin settings to their own config file
    assert 'lazy: true' in settings.config_path.read_text()


def test_plugin_settings_restore_defaults(mock_pm, pref, monkeypatch):
    settings = get_plugin_settings('my-plugin')
    settings.reader.lazy = True

    monkeypatch.setattr(
        QMessageBox,
        'question',
        lambda *a, **k: QMessageBox.StandardButton.RestoreDefaults,
    )
    pref._restore_default_dialog()

    # Restore defaults resets plugin settings, like it resets napari's own
    assert settings.reader.lazy is False


def test_plugin_settings_restore_page(mock_pm, pref, monkeypatch):
    settings = get_plugin_settings('my-plugin')
    settings.reader.lazy = True
    assert get_settings().appearance.theme == 'light'

    # Find the row for my-plugin in pref._list
    plugin_row = None
    for row in range(pref._list.count()):
        if pref._list.item(row).text() == settings.display_name:
            plugin_row = row
            break
    assert plugin_row is not None

    pref._list.setCurrentRow(plugin_row)
    assert pref._button_restore_page.isEnabled()

    captured_title = []
    captured_text = []

    def fake_question(parent, title, text, buttons, defaultButton):
        captured_title.append(title)
        captured_text.append(text)
        return QMessageBox.StandardButton.RestoreDefaults

    monkeypatch.setattr(QMessageBox, 'question', fake_question)
    pref._restore_page_dialog()

    assert captured_title[0] == 'Restore Page Settings'
    assert settings.display_name in captured_text[0]
    # Plugin settings are reset
    assert settings.reader.lazy is False
    # Napari settings are untouched
    assert get_settings().appearance.theme == 'light'


def test_dask_widget(qtbot, pref):
    dask_widget = pref._stack.currentWidget().widget().widget.widgets['dask']
    def_dask_enabled = True
    settings = pref._settings

    # check custom widget definition and default value for dask cache `enabled` setting
    assert isinstance(dask_widget, HorizontalObjectSchemaWidget)
    assert settings.application.dask.enabled == def_dask_enabled
    assert dask_widget.state['enabled'] == def_dask_enabled

    # check changing dask cache `enabled` setting via widget
    new_dask_enabled = False
    dask_widget.state = {
        'enabled': new_dask_enabled,
        'cache': dask_widget.state['cache'],
    }
    assert settings.application.dask.enabled == new_dask_enabled
    assert dask_widget.state['enabled'] == new_dask_enabled
    assert dask_widget.widgets['enabled'].state == new_dask_enabled

    # check changing dask `enabled` setting via settings object (to default value)
    settings.application.dask.enabled = def_dask_enabled
    assert dask_widget.state['enabled'] == def_dask_enabled
    assert dask_widget.widgets['enabled'].state == def_dask_enabled


def test_font_size_widget(qtbot, pref):
    font_size_widget = (
        pref._stack.widget(1).widget().widget.widgets['font_size']
    )
    def_font_size = 12 if sys.platform == 'darwin' else 9

    # check custom widget definition usage for the font size setting
    # and default values
    assert isinstance(font_size_widget, FontSizeSchemaWidget)
    assert get_settings().appearance.font_size == def_font_size
    assert font_size_widget.state == def_font_size

    # check setting a new font size value via widget
    new_font_size = 14
    font_size_widget.state = new_font_size
    assert get_settings().appearance.font_size == new_font_size

    # verify that a theme change preserves the font size value
    assert get_settings().appearance.theme == 'light'
    get_settings().appearance.theme = 'dark'
    assert get_settings().appearance.font_size == new_font_size
    assert font_size_widget.state == new_font_size

    # check reset button works
    font_size_widget._reset_button.click()
    assert get_settings().appearance.font_size == def_font_size
    assert font_size_widget.state == def_font_size


@pytest.mark.parametrize(
    ('enum_setting_name', 'enum_setting_class'),
    [
        ('new_labels_dtype', LabelDTypes),
        ('brush_size_on_mouse_move_modifiers', BrushSizeOnMouseModifiers),
    ],
)
def test_StrEnum_widgets(qtbot, pref, enum_setting_name, enum_setting_class):
    enum_widget = (
        pref._stack.currentWidget().widget().widget.widgets[enum_setting_name]
    )
    settings = pref._settings

    # check custom widget definition and widget value follows setting
    assert isinstance(enum_widget, EnumSchemaWidget)
    assert enum_widget.state == getattr(
        settings.application, enum_setting_name
    )

    # check changing setting via widget
    for idx in range(enum_widget.count()):
        item_text = enum_widget.itemText(idx)
        item_data = enum_widget.itemData(idx)
        enum_widget.setCurrentText(item_text)
        assert getattr(settings.application, enum_setting_name) == item_data
        assert enum_widget.state == item_data

    # check changing setting updates widget
    for enum_value in enum_setting_class:
        setattr(settings.application, enum_setting_name, enum_value)
        assert enum_widget.state == enum_value


def test_bool_enum_widget(qtbot):
    # napari has no built-in boolean enum widgets, so construct one directly
    enum_widget = WidgetBuilder().create_widget(
        {
            'type': 'boolean',
            'enum': [True, False],
        },
        {},
    )
    qtbot.addWidget(enum_widget)

    assert isinstance(enum_widget, EnumSchemaWidget)
    assert enum_widget.state is True

    enum_widget.state = False
    assert enum_widget.state is False


def test_highlight_widget(qtbot, pref):
    highlight_widget = (
        pref._stack.widget(1).widget().widget.widgets['highlight']
    )
    settings = pref._settings

    # check custom widget definition and widget follows settings values
    assert isinstance(highlight_widget, HighlightPreviewWidget)
    assert (
        highlight_widget.state['highlight_color']
        == settings.appearance.highlight.highlight_color
    )
    assert (
        highlight_widget.state['highlight_thickness']
        == settings.appearance.highlight.highlight_thickness
    )

    # check changing setting via widget
    new_widget_values = {
        'highlight_thickness': 5,
        'highlight_color': [0.6, 0.6, 1.0, 1.0],
    }
    highlight_widget.setValue(new_widget_values)
    npt.assert_allclose(
        settings.appearance.highlight.highlight_color,
        new_widget_values['highlight_color'],
    )
    assert (
        settings.appearance.highlight.highlight_thickness
        == new_widget_values['highlight_thickness']
    )

    # check changing setting updates widget
    new_setting_values = {
        'highlight_thickness': 1,
        'highlight_color': [0.5, 0.6, 1.0, 1.0],
    }

    settings.appearance.highlight.highlight_color = new_setting_values[
        'highlight_color'
    ]
    npt.assert_allclose(
        highlight_widget.state['highlight_color'],
        new_setting_values['highlight_color'],
    )

    settings.appearance.highlight.highlight_thickness = new_setting_values[
        'highlight_thickness'
    ]
    assert (
        highlight_widget.state['highlight_thickness']
        == new_setting_values['highlight_thickness']
    )


def test_preferences_dialog_accept(qtbot, pref):
    with qtbot.waitSignal(pref.finished):
        pref.accept()
    assert get_settings().appearance.theme == 'light'


def test_preferences_dialog_ok(qtbot, pref):
    with qtbot.waitSignal(pref.finished):
        pref._button_ok.click()
    assert get_settings().appearance.theme == 'light'


def test_preferences_dialog_close(qtbot, pref):
    with qtbot.waitSignal(pref.finished):
        pref.close()
    assert get_settings().appearance.theme == 'dark'


def test_preferences_dialog_escape(qtbot, pref):
    with qtbot.waitSignal(pref.finished):
        qtbot.keyPress(pref, Qt.Key.Key_Escape)
    assert get_settings().appearance.theme == 'dark'


@pytest.mark.key_bindings
def test_preferences_dialog_cancel(qtbot, pref):
    with qtbot.waitSignal(pref.finished):
        pref._button_cancel.click()
    assert get_settings().appearance.theme == 'dark'
    assert get_settings().shortcuts.shortcuts[
        'napari:toggle_selected_visibility'
    ] == [KeyBinding.from_str('V')]


@pytest.mark.key_bindings
def test_preferences_dialog_restore(qtbot, pref, monkeypatch):
    theme_widget = pref._stack.widget(1).widget().widget.widgets['theme']
    highlight_widget = (
        pref._stack.widget(1).widget().widget.widgets['highlight']
    )
    shortcut_widget = (
        pref._stack.widget(3).widget().widget.widgets['shortcuts']
    )

    assert get_settings().appearance.theme == 'light'
    assert theme_widget.state == 'light'
    assert get_settings().appearance.highlight.highlight_thickness == 5
    assert highlight_widget.state['highlight_thickness'] == 5
    assert get_settings().shortcuts.shortcuts[
        'napari:toggle_selected_visibility'
    ] == [KeyBinding.from_str('U')]
    assert KeyBinding.from_str(
        Shortcut.parse_platform(
            # 12 is the row for 'napari:toggle_selected_visibility'
            shortcut_widget._table.item(
                12, shortcut_widget._shortcut_col
            ).text()
        )
    ) == KeyBinding.from_str('U')

    monkeypatch.setattr(
        QMessageBox,
        'question',
        lambda *a, **k: QMessageBox.StandardButton.RestoreDefaults,
    )
    pref._restore_default_dialog()

    assert get_settings().appearance.theme == 'dark'
    assert theme_widget.state == 'dark'
    assert get_settings().appearance.highlight.highlight_thickness == 1
    assert highlight_widget.state['highlight_thickness'] == 1
    assert get_settings().shortcuts.shortcuts[
        'napari:toggle_selected_visibility'
    ] == [KeyBinding.from_str('V')]
    assert KeyBinding.from_str(
        Shortcut.parse_platform(
            shortcut_widget._table.item(
                # 12 is the row index for 'napari:toggle_selected_visibility'
                12,
                shortcut_widget._shortcut_col,
            ).text()
        )
    ) == KeyBinding.from_str('V')


@pytest.mark.key_bindings
def test_preferences_dialog_restore_single_page(qtbot, pref, monkeypatch):
    theme_widget = pref._stack.widget(1).widget().widget.widgets['theme']
    highlight_widget = (
        pref._stack.widget(1).widget().widget.widgets['highlight']
    )

    assert get_settings().appearance.theme == 'light'
    assert theme_widget.state == 'light'
    assert get_settings().appearance.highlight.highlight_thickness == 5
    assert highlight_widget.state['highlight_thickness'] == 5
    assert get_settings().shortcuts.shortcuts[
        'napari:toggle_selected_visibility'
    ] == [KeyBinding.from_str('U')]

    # Row 1 is Appearance
    pref._list.setCurrentRow(1)
    assert pref._button_restore_page.isEnabled()

    captured_title = []
    captured_text = []

    def fake_question(parent, title, text, buttons, defaultButton):
        captured_title.append(title)
        captured_text.append(text)
        return QMessageBox.StandardButton.RestoreDefaults

    monkeypatch.setattr(QMessageBox, 'question', fake_question)
    pref._restore_page_dialog()

    assert captured_title[0] == 'Restore Page Settings'
    assert 'Appearance' in captured_text[0]
    # Appearance settings were restored to defaults
    assert get_settings().appearance.theme == 'dark'
    assert theme_widget.state == 'dark'
    assert get_settings().appearance.highlight.highlight_thickness == 1
    assert highlight_widget.state['highlight_thickness'] == 1
    # Shortcuts was NOT reset
    assert get_settings().shortcuts.shortcuts[
        'napari:toggle_selected_visibility'
    ] == [KeyBinding.from_str('U')]


def test_preferences_dialog_restore_page_separator(pref, monkeypatch):
    separator_row = None
    for row in range(pref._list.count()):
        if '----' in pref._list.item(row).text():
            separator_row = row
            break
    assert separator_row is not None

    pref._list.setCurrentRow(separator_row)
    assert not pref._button_restore_page.isEnabled()

    called = []
    monkeypatch.setattr(
        QMessageBox, 'question', lambda *a, **k: called.append(True)
    )
    pref._restore_page_dialog()
    assert not called


@skip_local_focus
@skip_on_mac_ci
@pytest.mark.key_bindings
@pytest.mark.parametrize(
    'confirm_key',
    ['enter', 'return', 'tab'],
)
def test_preferences_dialog_not_dismissed_by_keybind_confirm(
    qtbot, pref, confirm_key
):
    """This test ensures that when confirming a keybinding change, the dialog is not dismissed.

    Notes:
        * Skipped on macOS CI due to accessibility permissions not being
          settable on macOS GitHub Actions runners.
    """
    shortcut_widget = (
        pref._stack.widget(3).widget().widget.widgets['shortcuts']
    )
    pref._stack.setCurrentIndex(3)
    # ensure the dialog is showing
    pref.show()
    qtbot.waitExposed(pref)
    assert pref.isVisible()
    # 12 is the row for 'napari:toggle_selected_visibility'
    shortcut = shortcut_widget._table.item(
        12, shortcut_widget._shortcut_col
    ).text()
    assert shortcut == 'U'

    x = shortcut_widget._table.columnViewportPosition(
        shortcut_widget._shortcut_col
    )
    # 12 is the row for 'napari:toggle_selected_visibility'
    y = shortcut_widget._table.rowViewportPosition(12)

    item_pos = QPoint(x, y)
    qtbot.mouseClick(
        shortcut_widget._table.viewport(),
        Qt.MouseButton.LeftButton,
        pos=item_pos,
    )
    qtbot.mouseDClick(
        shortcut_widget._table.viewport(),
        Qt.MouseButton.LeftButton,
        pos=item_pos,
    )
    qtbot.waitUntil(lambda: QApplication.focusWidget() is not None)

    editor = QApplication.focusWidget()
    assert editor is not None
    # Send a ShortcutOverride event to trigger Delete handling,
    # which clears the selected shortcut text
    delete_event = QKeyEvent(
        QEvent.Type.ShortcutOverride,
        Qt.Key.Key_Delete,
        Qt.KeyboardModifier.NoModifier,
    )
    QApplication.sendEvent(editor, delete_event)
    qtbot.wait(100)

    # Confirm the change with the given key
    confirm_key_map = {
        'enter': Qt.Key.Key_Enter,
        'return': Qt.Key.Key_Return,
        'tab': Qt.Key.Key_Tab,
    }
    QTest.keyClick(editor, confirm_key_map[confirm_key])
    qtbot.wait(100)

    # ensure the dialog is still open
    assert pref.isVisible()

    # verify that the keybind is changed
    shortcut = shortcut_widget._table.item(
        12, shortcut_widget._shortcut_col
    ).text()
    assert shortcut == ''


def test_startup_script_file_extension(pref):
    startup_script_widget = (
        pref._stack.widget(0).widget().widget.widgets['startup_script']
    )
    assert startup_script_widget.file_filter() == 'File (*.py)'


def test_restore_page_invalid_index(pref, monkeypatch):
    called = []
    monkeypatch.setattr(
        QMessageBox, 'question', lambda *a, **k: called.append(True)
    )
    # selecting an invalid index disables the page-reset button and is ignored
    pref._list.setCurrentRow(-1)
    assert not pref._button_restore_page.isEnabled()
    assert pref._button_restore_page.toolTip() == ''

    pref._restore_page_dialog()
    assert not called


def test_restore_page_preserves_excluded_fields(pref, monkeypatch):
    settings = get_settings()
    # Modify visible and hidden (preferences_exclude) fields on Application
    settings.application.playback_fps = 24
    settings.application.dask.enabled = False
    settings.application.open_history = ['/tmp/example']
    settings.application.window_size = (800, 600)

    # Modify visible and hidden (preferences_exclude) fields on Plugins
    settings.plugins.extension2reader = {'.tif': 'my-reader'}
    settings.plugins.extension2writer = {'.tif': 'my-writer'}
    settings.plugins.disabled_plugins = {'some-disabled-plugin'}

    monkeypatch.setattr(
        QMessageBox,
        'question',
        lambda *a, **k: QMessageBox.StandardButton.RestoreDefaults,
    )

    # Reset Application page (row 0) via button click
    pref._list.setCurrentRow(0)
    pref._button_restore_page.click()

    assert settings.application.playback_fps == 10
    assert settings.application.dask.enabled is True
    assert settings.application.open_history == ['/tmp/example']
    assert settings.application.window_size == (800, 600)

    # Reset Plugins page
    plugins_row = next(
        row
        for row in range(pref._list.count())
        if pref._list.item(row).text() == 'Plugins'
    )
    pref._list.setCurrentRow(plugins_row)
    pref._button_restore_page.click()

    assert settings.plugins.extension2reader == {}
    assert settings.plugins.extension2writer == {'.tif': 'my-writer'}
    assert settings.plugins.disabled_plugins == {'some-disabled-plugin'}
