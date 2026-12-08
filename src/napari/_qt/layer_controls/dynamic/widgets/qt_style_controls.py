from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
from qtpy.QtCore import Qt
from qtpy.QtGui import QImage, QPixmap
from qtpy.QtWidgets import (
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)
from superqt import QEnumComboBox, QLabeledDoubleRangeSlider

from napari._qt.dialogs.qt_modal import QtPopup
from napari._qt.layer_controls.dynamic.widgets.qt_widget_controls_base import (
    QtWidgetControlsBase,
    QtWrappedLabel,
)
from napari._qt.utils import qt_signals_blocked
from napari._qt.widgets.qt_color_swatch import QColorSwatchEdit
from napari._qt.widgets.qt_colormap_picker import QtColormapPicker
from napari.layers.style_mixin import _color_channels
from napari.layers.utils.color_encoding import (
    ColorEncodingType,
    _calculate_contrast_limits,
    _guess_color_encoding_type,
)
from napari.layers.utils.layer_utils import _unique_element
from napari.utils.color import ColorValue
from napari.utils.colormaps import Colormap
from napari.utils.colormaps.categorical_colormap import CategoricalColormap
from napari.utils.events import disconnect_events
from napari.utils.notifications import show_warning

if TYPE_CHECKING:
    from collections.abc import Callable

    import pandas as pd

    from napari.layers import Layer
    from napari.layers.utils.color_encoding import ColorEncoding
    from napari.layers.utils.style_encoding import StyleCollection
    from napari.utils.events import EmitterGroup

    class StyledLayer(Protocol):
        Style: type[StyleCollection]
        events: EmitterGroup
        features: pd.DataFrame
        feature_defaults: pd.DataFrame

        @property
        def style(self) -> StyleCollection: ...
        @style.setter
        def style(self, style: dict | StyleCollection) -> None: ...

        def _update_encoding(
            self, channel: str, **changes: Any
        ) -> ColorEncoding: ...
        def _get_current_color(self, channel: str) -> str: ...
        def _set_current_color(self, channel: str, color: Any) -> None: ...


_NONE_STRING = '<---->'
_PREVIEW_SIZE = (18, 64)
_MAX_CATEGORIES = 32


class QtStyleControl(QtWidgetControlsBase):
    """
    Class that wraps the connection of events/signals between the style
    encodings of layers and Qt widgets, with one row per color channel.

    Parameters
    ----------
    parent: qtpy.QtWidgets.QWidget
        An instance of QWidget that will be used as widgets parent
    layers : list[napari.layers.Layer]
        A list of napari layers using the StyledLayerMixin.

    Attributes
    ----------
    channel_widgets : dict[str, QtColorEncodingWidget]
        Widget controlling the encoding of each color channel common to all layers.
    channel_labels : dict[str, QtWrappedLabel]
        Label of each channel widget.
    """

    _layers: list[StyledLayer]

    def __init__(
        self,
        layers: list[Layer],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(layers, parent)

        channels = [
            channel
            for channel in _color_channels(self._layers[0].Style)
            if all(
                channel in _color_channels(layer.Style)
                for layer in self._layers
            )
        ]
        self.channel_widgets = {
            channel: QtColorEncodingWidget(self._layers, channel, parent)
            for channel in channels
        }
        self.channel_labels = {
            channel: QtWrappedLabel(f'{channel.replace("_", " ")}:')
            for channel in channels
        }

        # connect any layer change to update the qt widgets as appropriate
        for layer in self._layers:
            layer.events.features.connect(self._on_features_change)
            layer.style.events.connect(self._on_style_change)
            for channel in channels:
                getattr(layer.events, f'current_{channel}').connect(
                    self._on_style_change
                )

        self._on_features_change()

    def _on_style_change(self) -> None:
        for widget in self.channel_widgets.values():
            widget.sync()

    def _on_features_change(self) -> None:
        features = _common_features(self._layers)
        for widget in self.channel_widgets.values():
            widget.set_features(features)

    def disconnect_widget_controls(self) -> None:
        super().disconnect_widget_controls()
        for layer in self._layers:
            disconnect_events(layer.style.events, self)

    def get_widget_controls(
        self,
    ) -> list[tuple[QtWrappedLabel, QWidget] | tuple[QWidget]]:
        return [
            (self.channel_labels[channel], widget)
            for channel, widget in self.channel_widgets.items()
        ]


class QtColorEncodingWidget(QWidget):
    """
    Widget controlling the color encoding of one style channel of layers.

    Shows the current color, if colors are set directly, or the colormap (or
    a preview of the colors) mapped from the feature selected in the "by"
    combobox. The type and the other fields of the encoding can be edited in
    a popup.

    Parameters
    ----------
    layers : list[napari.layers.Layer]
        A list of napari layers using the StyledLayerMixin.
    channel : str
        The name of the style channel, e.g. 'face_color'.
    parent : qtpy.QtWidgets.QWidget, optional
        The parent widget.

    Attributes
    ----------
    color_edit : napari._qt.widgets.qt_color_swatch.QColorSwatchEdit
        Edits the current color, shown if colors are set directly.
    colormap_picker : napari._qt.widgets.qt_colormap_picker.QtColormapPicker
        Picks the colormap, shown if colors are mapped from a feature with one.
    preview : qtpy.QtWidgets.QLabel
        Previews the colors, shown if colors are mapped from a feature otherwise.
    feature_combobox : qtpy.QtWidgets.QComboBox
        Selects the feature to map to colors, or none to set colors directly.
    edit_button : qtpy.QtWidgets.QPushButton
        Opens the popup to edit the whole encoding.
    """

    def __init__(
        self,
        layers: list[StyledLayer],
        channel: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._layers = layers
        self._channel = channel
        name = channel.replace('_', ' ')

        self.color_edit = QColorSwatchEdit(
            tooltip=f'Click to set the {name} of the current selection and anything added afterwards.',
        )
        self.colormap_picker = QtColormapPicker()
        self.preview = QLabel()
        self.preview.setToolTip(f'{name} mapped from a feature')
        self._stack = QStackedWidget()
        self._stack.addWidget(self.color_edit)
        self._stack.addWidget(self.colormap_picker)
        self._stack.addWidget(self.preview)
        self.feature_combobox = QComboBox()
        self.feature_combobox.setToolTip(
            f'Feature to map to {name}, or {_NONE_STRING} to set it directly'
        )
        self.edit_button = QPushButton('⋯')
        self.edit_button.setObjectName('styleEditButton')
        self.edit_button.setToolTip(f'Edit the {name} encoding')

        _fit_to_contents(self.feature_combobox)
        # do not take extra vertical space in the layer controls
        self.setSizePolicy(
            QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed
        )
        # match the background of the layer controls
        for widget in (
            self,
            self._stack,
            self.color_edit,
            self.colormap_picker,
        ):
            widget.setProperty('foreground', 'true')

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel('by'))
        layout.addWidget(self.feature_combobox)
        layout.addWidget(self._stack, stretch=1)
        layout.addWidget(self.edit_button)

        self.color_edit.color_changed.connect(self.change_current_color)
        self.colormap_picker.colormap_changed.connect(self.change_colormap)
        self.feature_combobox.textActivated.connect(self.change_feature)
        self.edit_button.clicked.connect(self.open_editor)

    def _encodings(self) -> list[ColorEncoding]:
        return [getattr(layer.style, self._channel) for layer in self._layers]

    def change_current_color(self, color: ColorValue) -> None:
        """Change the current color of the channel in all layers."""
        for layer, encoding in zip(
            self._layers, self._encodings(), strict=True
        ):
            # the color edit is hidden for these, so the change is stale
            if (
                encoding.encoding_type
                in ColorEncodingType.feature_mapped_types()
            ):
                continue
            layer._set_current_color(self._channel, color)

    def change_colormap(self, colormap: Colormap) -> None:
        """Change the colormap of the channel in all layers."""
        if not _update_layers(self._layers, self._channel, colormap=colormap):
            self.sync()

    def change_feature(self, feature: str) -> None:
        """Map the given feature to colors, or set colors directly if none."""
        encodings = self._encodings()
        feature_mapped = all(
            encoding.encoding_type in ColorEncodingType.feature_mapped_types()
            for encoding in encodings
        )
        if feature == _NONE_STRING:
            if not feature_mapped:
                return
            # keep the mapped colors, so they can be edited per element
            changes = {'encoding_type': ColorEncodingType.MANUAL}
        else:
            if feature_mapped and all(e.feature == feature for e in encodings):
                # keep the encoding type, which may have been chosen in the editor
                return
            changes = {
                'feature': feature,
                # the guessed type is shown, so no need to warn about it
                'encoding_type': _guess_color_encoding_type(
                    self._layers[0].features, feature, warn=False
                ),
            }
        if not _update_layers(self._layers, self._channel, **changes):
            self.sync()

    def open_editor(self) -> None:
        """Open a popup to edit the whole encoding of the channel."""
        editor = QtColorEncodingEditor(self._layers, self._channel, self)
        editor.show_right_of_mouse()

    def set_features(self, features: list[str]) -> None:
        self.feature_combobox.clear()
        self.feature_combobox.addItem(_NONE_STRING)
        self.feature_combobox.addItems(features)
        self.sync()

    def sync(self) -> None:
        """Update the widgets from the encodings of the layers."""
        encodings = self._encodings()
        # None if the layers do not match
        encoding_type = _unique_element([e.encoding_type for e in encodings])
        feature_mapped = (
            encoding_type in ColorEncodingType.feature_mapped_types()
        )
        feature = _unique_element(
            [getattr(e, 'feature', None) for e in encodings]
        )

        self.edit_button.setEnabled(encoding_type is not None)
        if encoding_type is None or (feature_mapped and feature is None):
            self.preview.setText('mixed')
            self._stack.setCurrentWidget(self.preview)
        elif isinstance(getattr(encodings[0], 'colormap', None), Colormap):
            self.colormap_picker.setColormap(encodings[0].colormap)
            self._stack.setCurrentWidget(self.colormap_picker)
        elif feature_mapped:
            self.preview.setPixmap(_to_pixmap(_preview(encodings[0])))
            self._stack.setCurrentWidget(self.preview)
        else:
            color = _unique_element(
                [
                    layer._get_current_color(self._channel)
                    for layer in self._layers
                ]
            )
            if color is not None:
                with qt_signals_blocked(self.color_edit):
                    self.color_edit.setColor(color)
            self._stack.setCurrentWidget(self.color_edit)
        self.feature_combobox.setCurrentText(feature or _NONE_STRING)


class QtColorEncodingEditor(QtPopup):
    """
    Popup to edit the type and all the fields of the color encoding of one
    style channel. Changes are applied to all layers.

    The widgets are generated from the fields of the encoding model (see
    ``_field_editor``), so new encoding types or fields get an editor, as
    long as their field types are supported. Unsupported fields (e.g. the
    manual array with one color per element) are not shown.

    Parameters
    ----------
    layers : list[napari.layers.Layer]
        A list of napari layers using the StyledLayerMixin, whose encodings
        of the channel all have the same type.
    channel : str
        The name of the style channel, e.g. 'face_color'.
    parent : qtpy.QtWidgets.QWidget
        The parent widget.

    Attributes
    ----------
    type_combobox : superqt.QEnumComboBox
        Selects the type of the encoding.
    """

    def __init__(
        self, layers: list[StyledLayer], channel: str, parent: QWidget
    ) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self._layers = layers
        self._channel = channel

        self.type_combobox = QEnumComboBox(enum_class=ColorEncodingType)
        _fit_to_contents(self.type_combobox)
        self.type_combobox.currentEnumChanged.connect(self.change_type)
        type_form = QFormLayout()
        type_form.addRow(QLabel('encoding:'), self.type_combobox)
        self._fields = QWidget()
        layout = QVBoxLayout(self.frame)
        layout.addLayout(type_form)
        layout.addWidget(self._fields)

        self._build_fields()

    def encoding(self) -> ColorEncoding:
        """The encoding of the first layer, which is shown in the editor."""
        return getattr(self._layers[0].style, self._channel)

    def update_encoding(self, **changes: Any) -> bool:
        """Apply the given field changes to the encoding of all layers."""
        return _update_layers(self._layers, self._channel, **changes)

    def change_type(self, encoding_type: ColorEncodingType) -> None:
        self.update_encoding(encoding_type=encoding_type)
        # also reverts the type if updating failed
        self._build_fields()

    def _build_fields(self) -> None:
        encoding = self.encoding()
        with qt_signals_blocked(self.type_combobox):
            self.type_combobox.setCurrentEnum(encoding.encoding_type)

        fields = QWidget()
        form = QFormLayout(fields)
        form.setContentsMargins(0, 0, 0, 0)
        for name, field in type(encoding).model_fields.items():
            make_editor = _field_editor(name, field.annotation)
            if make_editor is not None:
                editor = make_editor(self, name, getattr(encoding, name))
                _fit_to_contents(editor)
                form.addRow(QLabel(f'{name.replace("_", " ")}:'), editor)

        self.frame.layout().replaceWidget(self._fields, fields)
        # hide it right away, it would cover other widgets until deleted
        self._fields.hide()
        self._fields.deleteLater()
        self._fields = fields
        self.adjustSize()


# The following functions make the editor widget of an encoding field,
# given the editor, the field name and its current value. They update
# the encoding of all layers when the widget changes.


def _color_editor(
    editor: QtColorEncodingEditor, name: str, value: ColorValue
) -> QWidget:
    widget = QColorSwatchEdit(initial_color=value)
    widget.color_changed.connect(
        lambda color: editor.update_encoding(**{name: color})
    )
    return widget


def _feature_editor(
    editor: QtColorEncodingEditor, name: str, value: str
) -> QWidget:
    widget = QComboBox()
    widget.addItems(_common_features(editor._layers))
    widget.setCurrentText(value)
    widget.textActivated.connect(
        lambda feature: editor.update_encoding(**{name: feature})
    )
    return widget


def _colormap_editor(
    editor: QtColorEncodingEditor, name: str, value: Colormap
) -> QWidget:
    widget = QtColormapPicker()
    widget.setColormap(value)
    widget.colormap_changed.connect(
        lambda colormap: editor.update_encoding(**{name: colormap})
    )
    return widget


def _contrast_limits_editor(
    editor: QtColorEncodingEditor,
    name: str,
    value: tuple[float, float] | None,
) -> QWidget:
    feature = editor.encoding().feature
    values = np.concatenate(
        [np.asarray(layer.features[feature]) for layer in editor._layers]
    )
    data_range = _calculate_contrast_limits(values) or (0, 1)
    value = value or data_range
    widget = QLabeledDoubleRangeSlider(Qt.Orientation.Horizontal)
    widget.setRange(min(value[0], data_range[0]), max(value[1], data_range[1]))
    widget.setValue(value)

    def _on_value_change(value: tuple[float, float]) -> None:
        # equal limits are invalid, which can happen while dragging
        if value[0] < value[1]:
            editor.update_encoding(**{name: tuple(value)})

    widget.valueChanged.connect(_on_value_change)
    return widget


def _categorical_colormap_editor(
    editor: QtColorEncodingEditor, name: str, value: CategoricalColormap
) -> QWidget:
    feature = editor.encoding().feature
    categories = np.unique(np.asarray(editor._layers[0].features[feature]))[
        :_MAX_CATEGORIES
    ]
    widget = QWidget()
    form = QFormLayout(widget)
    form.setContentsMargins(0, 0, 0, 0)

    def _on_color_change(category: Any, color: ColorValue) -> None:
        # the colormap may have changed since the editor was made
        colormap = getattr(editor.encoding(), name)
        editor.update_encoding(
            **{
                name: CategoricalColormap(
                    colormap={**colormap.colormap, category: color},
                    fallback_color=colormap.fallback_color,
                )
            }
        )

    for category, color in zip(categories, value.map(categories), strict=True):
        swatch = QColorSwatchEdit(initial_color=color)
        swatch.color_changed.connect(partial(_on_color_change, category))
        form.addRow(QLabel(str(category)), swatch)
    return widget


_ANNOTATION_EDITORS: dict[Any, Callable[..., QWidget]] = {
    ColorValue: _color_editor,
    Colormap: _colormap_editor,
    CategoricalColormap: _categorical_colormap_editor,
}


def _field_editor(name: str, annotation: Any) -> Callable[..., QWidget] | None:
    """Returns the function that makes the editor of a field, if supported."""
    # these types are too generic to tell what the field is for
    if name == 'feature':
        return _feature_editor
    if name == 'contrast_limits':
        return _contrast_limits_editor
    return _ANNOTATION_EDITORS.get(annotation)


def _fit_to_contents(widget: QWidget) -> None:
    """Makes comboboxes wide enough for their contents.

    The width of color line edits is set in the stylesheet, as it depends on the font.
    """
    if isinstance(widget, QComboBox):
        widget.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)


def _update_layers(
    layers: list[StyledLayer], channel: str, **changes: Any
) -> bool:
    """Updates the encoding of a channel in all layers, or in none if it fails."""
    try:
        encodings = [
            layer._update_encoding(channel, **changes) for layer in layers
        ]
    except (ValueError, TypeError) as e:
        # e.g. a feature mapped encoding without features
        show_warning(str(e))
        return False
    for layer, encoding in zip(layers, encodings, strict=True):
        layer.style = {channel: encoding}
    return True


def _common_features(layers: list[StyledLayer]) -> list[str]:
    return sorted(
        set.intersection(
            *[{str(c) for c in layer.features.columns} for layer in layers]
        )
    )


def _preview(encoding: ColorEncoding) -> np.ndarray:
    """Returns an RGBA image previewing the colors of a feature mapped encoding,
    with one block per distinct color."""
    colors = np.unique(np.atleast_2d(encoding._values), axis=0)
    if len(colors) == 0:
        colors = np.atleast_2d(encoding.fallback)
    width = _PREVIEW_SIZE[1]
    blocks = np.repeat(colors, -(-width // len(colors)), axis=0)[:width]
    image = np.broadcast_to(blocks, (_PREVIEW_SIZE[0], *blocks.shape))
    return np.round(255 * image).astype(np.uint8).copy()


def _to_pixmap(image: np.ndarray) -> QPixmap:
    height, width, _ = image.shape
    return QPixmap.fromImage(
        QImage(
            image.data,
            width,
            height,
            4 * width,
            QImage.Format.Format_RGBA8888,
        ).copy()
    )
