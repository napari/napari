import numpy as np

from napari._vispy.overlays.scale_bar import VispyScaleBarOverlay
from napari._vispy.utils.qt_font import FontInfo
from napari.components import ViewerModel
from napari.components.overlays import ScaleBarOverlay


def test_scale_bar_instantiation(viewer_model: ViewerModel):
    img = viewer_model.add_image(data=np.zeros((10, 10)), name='test')
    model = ScaleBarOverlay()
    font_info = FontInfo()
    vispy_scale_bar = VispyScaleBarOverlay(
        overlay=model, viewer=viewer_model, font_info=font_info
    )
    assert vispy_scale_bar.overlay.length is None
    model.length = 50
    assert vispy_scale_bar.overlay.length == 50
    assert vispy_scale_bar._unit.units == viewer_model.layers.units[-1]

    img.units = ('um', 'um')
    vispy_scale_bar._on_unit_change()
    assert vispy_scale_bar._unit.units == viewer_model.layers.units[-1]


def test_scale_bar_inconsistent_units_default_to_pixel(
    viewer_model: ViewerModel,
):
    img1 = viewer_model.add_image(data=np.zeros((10, 10)), name='test1')
    _img2 = viewer_model.add_image(
        data=np.zeros((10, 10)), name='test2', units=('um', 'um')
    )
    model = ScaleBarOverlay()
    vispy_scale_bar = VispyScaleBarOverlay(
        overlay=model, viewer=viewer_model, font_info=FontInfo()
    )
    # dimensionless when inconsistent
    assert vispy_scale_bar._unit.units.dimensionless
    img1.units = ('um', 'um')
    vispy_scale_bar._on_unit_change()
    assert vispy_scale_bar._unit.units == 'micrometer'


def test_scale_bar_width_ratio(
    viewer_model: ViewerModel,
):
    viewer_model.add_image(data=np.zeros((10, 10)), name='test1')
    model = ScaleBarOverlay()
    vispy_scale_bar = VispyScaleBarOverlay(
        overlay=model, viewer=viewer_model, font_info=FontInfo()
    )

    viewer_model.canvas.size = (1000, 1000)
    viewer_model.scene.camera.zoom = 1

    model.canvas_ratio = 0.5
    assert vispy_scale_bar._canvas_length == 500
    model.canvas_ratio = 0.2
    assert vispy_scale_bar._canvas_length == 200

    # weird values should get the closest "nice" value below from `utils._units.PREFERRED_VALUES`
    model.canvas_ratio = 0.45
    assert vispy_scale_bar._canvas_length == 200
    model.canvas_ratio = 0.16
    assert vispy_scale_bar._canvas_length == 150
