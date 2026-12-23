import numpy as np
import pytest
from vispy.scene import SceneCanvas

from napari._tests.utils import assert_colors_equal
from napari._vispy.overlays.colorbar import (
    MAX_LEGEND_ROWS,
    StyleChannelWrapper,
    VispyColorBarOverlay,
)
from napari._vispy.utils.qt_font import FontInfo
from napari.components import ViewerModel
from napari.layers import Labels
from napari.layers._tests._styled_layer import StyledLayer
from napari.utils.events import Event

FEATURES = {'kind': ['b', 'a', np.nan, 'b'], 'value': [0.0, 1.0, 2.0, 3.0]}


class VisibleStyledLayer(StyledLayer):
    """A styled layer with the visibility that overlays rely on."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.visible = True
        self.events.add(visible=Event)


def _make_overlay(layer, canvas, overlay_key: str = 'face_colorbar'):
    overlay = layer._overlays[overlay_key]
    overlay.visible = True
    return VispyColorBarOverlay(
        layer=layer,
        overlay=overlay,
        viewer=ViewerModel(),
        font_info=FontInfo(),
        # the ticks of the gradient need the dpi of a canvas
        parent=canvas.scene,
    )


def test_categories_in_order_of_first_use():
    layer = StyledLayer(features=FEATURES)
    layer.style.face_color = {'feature': 'kind', 'colormap': ['red', 'blue']}

    labels, colors = StyleChannelWrapper(layer, 'face_color').categories

    # nan values are a single category
    assert labels == ['b', 'a', 'nan']
    assert_colors_equal(colors, layer.face_color[:3])


def test_categories_are_capped():
    kinds = [str(i) for i in range(MAX_LEGEND_ROWS + 5)]
    layer = StyledLayer(features={'kind': kinds})
    layer.style.face_color = {'feature': 'kind', 'colormap': ['red', 'blue']}

    labels, colors = StyleChannelWrapper(layer, 'face_color').categories

    assert len(labels) == MAX_LEGEND_ROWS
    assert len(colors) == MAX_LEGEND_ROWS - 1
    assert labels[-1] == '… and 6 more'


def test_categories_of_other_encodings():
    layer = StyledLayer(features=FEATURES)
    wrapper = StyleChannelWrapper(layer, 'face_color')

    assert wrapper.categories is None

    layer.style.face_color = {'feature': 'value', 'colormap': 'gray'}

    assert wrapper.categories is None


@pytest.mark.usefixtures('qapp')
def test_colorbar_overlay_shows_the_encoding():
    layer = VisibleStyledLayer(features=FEATURES)
    canvas = SceneCanvas()
    vispy_overlay = _make_overlay(layer, canvas)
    node = vispy_overlay.node

    # a constant color has nothing to show
    assert not node.visible

    layer.style.face_color = {'feature': 'value', 'colormap': 'gray'}

    assert node.visible
    assert node.img.visible
    assert not node.labels.visible

    layer.style.face_color = {'feature': 'kind', 'colormap': ['red', 'blue']}

    assert node.visible
    assert not node.img.visible
    assert not node.box.visible
    assert not node.ticks.visible
    assert node.labels.visible
    assert node.labels.text == ['b', 'a', 'nan']
    # the overlay extents span the swatches (the overlay size), margin and
    # label text, so nothing ends up off-canvas
    size = layer._overlays['face_colorbar'].size
    margin = size[0] * 0.2
    assert node.labels.pos[0, 0] == size[0] + margin
    width, _ = node.labels.get_width_height()
    line_height = node.labels.get_line_height()
    assert vispy_overlay.x_size == pytest.approx(size[0] + margin + width)
    # padding above and below the content matches the gradient colorbar
    assert vispy_overlay.y_size == pytest.approx(size[1] + line_height / 2)

    # new features update the legend
    layer.features = {'kind': ['c', 'c', 'c', 'c']}

    assert node.labels.text == ['c']

    layer.style.face_color = 'red'

    assert not node.visible
    canvas.close()


@pytest.mark.usefixtures('qapp')
def test_labels_categorical_color_legend():
    layer = Labels(
        np.array([[1, 2], [2, 2]]),
        # transparent so the mapping has a default color and warns not
        colormap={1: 'red', 2: 'blue', None: 'transparent'},
    )
    canvas = SceneCanvas()
    vispy_overlay = _make_overlay(layer, canvas, overlay_key='colorbar')
    node = vispy_overlay.node

    assert node.visible
    assert not node.img.visible
    assert not node.ticks.visible
    assert node.swatches.visible
    assert node.labels.visible
    assert node.labels.text == ['1', '2']
    categories = vispy_overlay.source_wrapper.categories
    assert categories is not None
    assert_colors_equal(categories[1], ['red', 'blue'])

    # cycling back to random colors leaves nothing to show
    layer.new_colormap()

    assert not node.visible
    canvas.close()
