import numpy as np

from napari._qt.layer_controls.qt_vectors_controls import QtVectorsControls
from napari.layers import Vectors

_VECTORS = np.zeros((2, 2, 2))


def test_building_controls_leaves_the_layer_unchanged(qtbot):
    layer = Vectors(
        _VECTORS,
        features={'phase': np.array([0.5, 1.5])},
        edge_color='yellow',
    )

    qtctrl = QtVectorsControls(layer)
    qtbot.addWidget(qtctrl)

    assert layer.style.edge_color.encoding_type == 'constant'
    np.testing.assert_allclose(layer.edge_color, [[1, 1, 0, 1], [1, 1, 0, 1]])


def test_color_change_from_controls_reaches_other_listeners(qtbot):
    layer = Vectors(
        _VECTORS,
        features={'phase': np.array([0.5, 1.5])},
        edge_color='phase',
    )
    qtctrl = QtVectorsControls(layer)
    qtbot.addWidget(qtctrl)
    heard = []
    layer.events.edge_color.connect(lambda event: heard.append(event))

    control = qtctrl._style_control.channel_widgets['edge_color']
    control.feature_combobox.textActivated.emit('<---->')

    assert layer.style.edge_color.encoding_type == 'manual'
    assert len(heard) == 1
