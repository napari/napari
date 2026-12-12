import cmap
import numpy as np
import pytest

from napari._qt.widgets.qt_colormap_picker import QtColormapPicker
from napari.utils.colormaps import (
    AVAILABLE_COLORMAPS,
    Colormap,
    ensure_colormap,
)


def _index_of(picker: QtColormapPicker, name: str) -> int:
    combobox = picker.colormap_combobox
    for index in range(combobox.count()):
        if (item := combobox.itemColormap(index)) and item.name == name:
            return index
    raise ValueError(f'{name} is not in the picker')


def test_set_colormap_does_not_emit(qtbot):
    picker = QtColormapPicker()
    qtbot.add_widget(picker)

    with qtbot.assertNotEmitted(picker.colormap_changed):
        picker.setColormap(ensure_colormap('magma'))
    assert picker.colormap_combobox.currentColormap().name == 'magma'


def test_pick_colormap(qtbot):
    picker = QtColormapPicker()
    qtbot.add_widget(picker)

    with qtbot.waitSignal(picker.colormap_changed) as blocker:
        picker.colormap_combobox.setCurrentIndex(_index_of(picker, 'viridis'))
    assert blocker.args[0] is AVAILABLE_COLORMAPS['viridis']


def test_pick_colormap_from_the_catalog(qtbot):
    picker = QtColormapPicker()
    qtbot.add_widget(picker)

    with qtbot.waitSignal(picker.colormap_changed) as blocker:
        picker.colormap_combobox.setCurrentColormap(cmap.Colormap('tab10'))
    colormap = blocker.args[0]
    assert colormap.name == 'tableau:tab10'
    assert AVAILABLE_COLORMAPS['tableau:tab10'] is colormap


def test_unregistered_colormap_can_be_picked_again(qtbot):
    picker = QtColormapPicker()
    qtbot.add_widget(picker)
    custom = Colormap(['red', 'blue'], name='not registered')

    picker.setColormap(custom)
    picker.setColormap(ensure_colormap('gray'))
    with qtbot.waitSignal(picker.colormap_changed) as blocker:
        picker.colormap_combobox.setCurrentIndex(
            _index_of(picker, 'not registered')
        )
    colormap = blocker.args[0]
    assert colormap.name == 'not registered'
    np.testing.assert_allclose(colormap.map([0, 1]), custom.map([0, 1]))


def test_make_colormap(qtbot, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        'napari._qt.utils.get_color', lambda **kwargs: '#005500'
    )
    picker = QtColormapPicker()
    qtbot.add_widget(picker)

    with qtbot.waitSignal(picker.colormap_changed) as blocker:
        picker.colorbar_label.click()
    assert blocker.args[0].name == '#005500'
    assert picker.colormap_combobox.currentColormap().name == '#005500'
