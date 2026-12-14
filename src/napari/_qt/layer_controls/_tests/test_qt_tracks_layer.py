import numpy as np
import pytest

from napari._qt.layer_controls.qt_tracks_controls import QtTracksControls
from napari.layers import Tracks


@pytest.fixture
def null_data() -> np.ndarray:
    return np.zeros((2, 4))


@pytest.fixture
def properties() -> dict[str, list]:
    return {
        'track_id': [0, 0],
        'time': [0, 0],
        'speed': [50, 30],
    }


def _color_by_text(controls: QtTracksControls) -> str:
    widget = controls._style_control.channel_widgets['color']
    return widget.feature_combobox.currentText()


def test_tracks_controls_color_by(null_data, properties, qtbot):
    """Check updating of the color feature combobox."""
    layer = Tracks(
        null_data,
        properties=properties,
        style={'color': {'feature': 'time', 'colormap': 'turbo'}},
    )
    controls = QtTracksControls(layer)
    qtbot.addWidget(controls)

    # verify the feature is initialized correctly
    assert _color_by_text(controls) == 'time'

    # update the feature from the layer model
    layer.style.color.feature = 'speed'
    assert _color_by_text(controls) == 'speed'

    # update the feature from the qt controls
    widget = controls._style_control.channel_widgets['color']
    widget.feature_combobox.textActivated.emit('track_id')
    assert layer.style.color.feature == 'track_id'
    assert _color_by_text(controls) == 'track_id'


@pytest.mark.parametrize('color_by', ['track_id', 'speed'])
def test_color_by_same_after_properties_change(
    null_data, properties, color_by, qtbot
):
    """See https://github.com/napari/napari/issues/5330"""
    layer = Tracks(
        null_data,
        properties=properties,
        style={'color': {'feature': color_by, 'colormap': 'turbo'}},
    )
    controls = QtTracksControls(layer)
    qtbot.addWidget(controls)
    assert _color_by_text(controls) == color_by

    # Change the properties value by removing the time column.
    layer.properties = {
        'track_id': properties['track_id'],
        'speed': properties['speed'],
    }

    assert layer.style.color.feature == color_by
    assert _color_by_text(controls) == color_by


def test_color_by_missing_after_properties_change(
    null_data, properties, qtbot
):
    """See https://github.com/napari/napari/issues/5330"""
    layer = Tracks(
        null_data,
        properties=properties,
        style={'color': {'feature': 'time', 'colormap': 'turbo'}},
    )
    controls = QtTracksControls(layer)
    qtbot.addWidget(controls)
    assert _color_by_text(controls) == 'time'

    # Change the properties value by removing the time column.
    with pytest.warns(
        UserWarning,
        match="Previous color feature 'time' not present in features. Falling back to track_id",
    ):
        layer.properties = {
            'track_id': properties['track_id'],
            'speed': properties['speed'],
        }

    assert layer.style.color.feature == 'track_id'
    assert _color_by_text(controls) == 'track_id'


def test_update_max_tail_length(null_data, properties, qtbot):
    """Check updating of the tail length slider beyond current maximum."""
    layer = Tracks(null_data, properties=properties)
    controls = QtTracksControls(layer)
    qtbot.addWidget(controls)

    # verify the max_length argument is initialized correctly
    assert (
        controls._tail_length_slider_control.tail_length_slider.maximum()
        == layer._max_length
    )

    # update max_length beyond the current value
    layer.tail_length = layer._max_length + 200
    assert (
        controls._tail_length_slider_control.tail_length_slider.maximum()
        == layer._max_length
    )


def test_update_max_head_length(null_data, properties, qtbot):
    """Check updating of the head length slider beyond current maximum."""
    layer = Tracks(null_data, properties=properties)
    controls = QtTracksControls(layer)
    qtbot.addWidget(controls)

    # verify the max_length argument is initialized correctly
    assert (
        controls._head_length_slider_control.head_length_slider.maximum()
        == layer._max_length
    )

    # update max_length beyond the current value
    layer.head_length = layer._max_length + 200
    assert (
        controls._head_length_slider_control.head_length_slider.maximum()
        == layer._max_length
    )
