from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from napari._qt.layer_controls.dynamic.widgets.qt_style_controls import (
    _NONE_STRING,
    QtColorEncodingEditor,
    QtStyleControl,
)
from napari.layers._tests._styled_layer import StyledLayer
from napari.layers.utils.color_encoding import ColorEncodingType

if TYPE_CHECKING:
    from napari._qt.layer_controls.dynamic._tests.conftest import QtWrap

FEATURES = {'value': [0.0, 1.0, 2.0], 'kind': ['a', 'b', 'a']}


@pytest.fixture
def layer() -> StyledLayer:
    return StyledLayer(features=FEATURES)


def _labels(editor: QtColorEncodingEditor) -> list[str]:
    form = editor._fields.layout()
    role = form.ItemRole.LabelRole
    return [
        form.itemAt(i, role).widget().text() for i in range(form.rowCount())
    ]


def test_one_row_per_color_channel(qt_wrap: QtWrap, layer: StyledLayer):
    control = qt_wrap.add_control(QtStyleControl([layer]))

    assert list(control.channel_widgets) == ['face_color', 'color']
    widget = control.channel_widgets['face_color']
    assert widget._stack.currentWidget() is widget.color_edit
    assert widget.feature_combobox.currentText() == _NONE_STRING


def test_color_by_feature(qt_wrap: QtWrap, layer: StyledLayer):
    control = qt_wrap.add_control(QtStyleControl([layer]))
    widget = control.channel_widgets['face_color']

    widget.feature_combobox.textActivated.emit('kind')
    assert layer.style.face_color.encoding_type == ColorEncodingType.NOMINAL
    assert widget._stack.currentWidget() is widget.preview

    widget.feature_combobox.textActivated.emit('value')
    assert layer.style.face_color.encoding_type == 'quantitative'
    assert widget._stack.currentWidget() is widget.colormap_picker

    # the mapped colors are kept, so they can be edited per element
    colors = layer.face_color.copy()
    widget.feature_combobox.textActivated.emit(_NONE_STRING)
    assert layer.style.face_color.encoding_type == ColorEncodingType.MANUAL
    np.testing.assert_allclose(layer.face_color, colors)
    assert widget._stack.currentWidget() is widget.color_edit


def test_colormap(qt_wrap: QtWrap, layer: StyledLayer):
    layer.face_color = 'value'
    control = qt_wrap.add_control(QtStyleControl([layer]))
    combobox = control.channel_widgets[
        'face_color'
    ].colormap_picker.colormap_combobox
    assert combobox.currentColormap().name == 'viridis'

    combobox.setCurrentIndex(combobox.findText('magma'))
    assert layer.style.face_color.colormap.name == 'magma'

    layer.style.face_color.colormap = 'gray'
    assert combobox.currentColormap().name == 'gray'


def test_current_color(qt_wrap: QtWrap, layer: StyledLayer):
    control = qt_wrap.add_control(QtStyleControl([layer]))
    widget = control.channel_widgets['face_color']

    widget.color_edit.setColor('red')
    assert layer.current_face_color == 'red'

    layer.current_face_color = 'blue'
    np.testing.assert_allclose(widget.color_edit.color, [0, 0, 1, 1])


def test_mismatched_layers(qt_wrap: QtWrap, layer: StyledLayer):
    other = StyledLayer(features=FEATURES, face_color='value')
    control = qt_wrap.add_control(QtStyleControl([layer, other]))
    widget = control.channel_widgets['face_color']

    assert widget.preview.text() == 'mixed'
    assert not widget.edit_button.isEnabled()


def test_identical_layers_are_not_mixed(qt_wrap: QtWrap, layer: StyledLayer):
    control = qt_wrap.add_control(
        QtStyleControl([layer, StyledLayer(features=FEATURES)])
    )
    widget = control.channel_widgets['face_color']

    assert widget._stack.currentWidget() is widget.color_edit
    assert widget.preview.text() != 'mixed'


def test_feature_pick_clears_mixed(qt_wrap: QtWrap, layer: StyledLayer):
    other = StyledLayer(features=FEATURES, face_color='value')
    control = qt_wrap.add_control(QtStyleControl([layer, other]))
    widget = control.channel_widgets['face_color']

    assert widget.preview.text() == 'mixed'

    widget.feature_combobox.textActivated.emit('kind')
    assert layer.style.face_color.encoding_type == 'nominal'
    assert other.style.face_color.encoding_type == 'nominal'
    assert widget.feature_combobox.currentText() == 'kind'
    assert widget.preview.text() != 'mixed'


def test_editor_fields_follow_the_encoding_type(qtbot, layer: StyledLayer):
    layer.face_color = 'value'
    editor = QtColorEncodingEditor([layer], 'face_color', None)
    qtbot.add_widget(editor)

    assert _labels(editor) == [
        'fallback:',
        'feature:',
        'colormap:',
        'contrast limits:',
    ]

    editor.type_combobox.setCurrentEnum(ColorEncodingType.NOMINAL)
    assert layer.style.face_color.encoding_type == 'nominal'
    assert _labels(editor) == ['fallback:', 'feature:', 'colormap:']

    editor.type_combobox.setCurrentEnum(ColorEncodingType.MANUAL)
    # the array of colors is not editable here
    assert _labels(editor) == ['default:']


def test_editor_reverts_invalid_changes(qtbot, monkeypatch):
    warnings = []
    monkeypatch.setattr(
        'napari._qt.layer_controls.dynamic.widgets.qt_style_controls.show_warning',
        warnings.append,
    )
    layer = StyledLayer()
    editor = QtColorEncodingEditor([layer], 'face_color', None)
    qtbot.add_widget(editor)

    editor.type_combobox.setCurrentEnum(ColorEncodingType.NOMINAL)

    assert 'requires at least one feature' in warnings[0]
    assert editor.type_combobox.currentEnum() == ColorEncodingType.CONSTANT
    assert layer.style.face_color.encoding_type == 'constant'
