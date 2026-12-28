from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from vispy.scene import Axis, Image, Line, Mesh, Node, STTransform

from napari._vispy.visuals.text import Text

if TYPE_CHECKING:
    from typing import Any

    import numpy.typing as npt
    from vispy.color import Colormap as VispyColormap
    from vispy.visuals.filters.clipper import Clipper

    from napari._vispy.utils.qt_font import FontInfo
    from napari.utils.color import ColorValue


class ColorBar(Node):
    """A colorbar/color legend visual.

    Shows either a gradient with ticks for continuous colormaps or a legend
    of colored swatches with labels for categorical colormaps."""

    _box_data = np.array(
        [
            [0, 0],
            [0, 1],
            [1, 1],
            [1, 0],
            [0, 0],
        ]
    )

    def __init__(self, font_info: FontInfo) -> None:
        super().__init__()
        self.ticks = Axis(
            pos=self._box_data[2:4],
            tick_direction=(1, 0),
            tick_width=2,
            tick_label_margin=4,
            axis_width=0,
            parent=self,
        )
        # override to use our class which works better with hidpi
        self.ticks.remove_subvisual(self.ticks._text)
        self.ticks._text = Text(
            font_size=self.ticks.tick_font_size,
            color=self.ticks.text_color,
            font_info=font_info,
        )
        self.ticks.add_subvisual(self.ticks._text)

        self.ticks.transform = STTransform()
        self.img = Image(parent=self)
        self.img.transform = STTransform()
        self.box = Line(
            pos=self._box_data,
            connect='strip',
            method='gl',
            width=1,
            antialias=True,
            parent=self,
        )
        self.box.transform = STTransform()

        # swatches and labels for the categorical data
        self.swatches = Mesh(parent=self)
        self.swatch_borders = Line(
            connect='segments',
            method='gl',
            width=1,
            antialias=True,
            parent=self,
        )
        self.labels = Text(
            anchor_x='left',
            anchor_y='center',
            font_info=font_info,
            parent=self,
        )

        self._texture_size = 250
        self._text_vertices_size = (0, 0)
        self.set_data_and_clim()
        self.show_categories(False)

    def set_data_and_clim(
        self,
        clim: tuple[float, float] = (0, 1),
        dtype: npt.DTypeLike = np.float32,
    ) -> None:
        gradient = np.linspace(clim[1], clim[0], self._texture_size).reshape(
            -1, 1
        )

        if np.issubdtype(dtype, np.integer):
            gradient = gradient.round()
        if np.issubdtype(dtype, np.bool_):
            # np.bool_ instead of np.bool to support numpy<2
            gradient = gradient.round()
            dtype = np.uint8  # bool unsupported in vispy

        self.img.set_data(gradient.astype(dtype))
        self.img.clim = clim

    def show_categories(self, show: bool) -> None:
        """Switch between the gradient colorbar and the legend of categories."""
        for visual in (self.img, self.box, self.ticks):
            visual.visible = not show
        for visual in (self.swatches, self.swatch_borders, self.labels):
            visual.visible = show

    def set_categories_and_get_text_size(
        self,
        labels: list[str],
        colors: npt.NDArray,
        size: tuple[float, float],
        font_size: float,
        foreground_color: ColorValue,
    ) -> tuple[float, float]:
        """Show a legend of categories.

        To use up similar space as the gradient, the swatches span the
        given size. Labels are written on the side.
        Swatches go only up to a max (determined by the MAX_LEGEND_ROWS),
        after which they are elided.

        Returns the width of the labels, and their line height, so the
        overlay extents can include them.
        """
        if not labels:
            # show nothing, rather than visuals without data
            for visual in (self.swatches, self.swatch_borders, self.labels):
                visual.visible = False
            return 0.0, 0.0

        x_size, y_size = size
        n_rows = len(labels)
        row_height = y_size / n_rows
        self.labels.font_size = font_size
        text_height = self.labels.get_line_height()
        # shift everything down by half the font size, like the gradient
        # colorbar does, so labels taller than the rows do not spill off
        # the top and both modes align
        centers = (np.arange(n_rows) + 0.5) * row_height + font_size / 2

        # a swatch spanning the row width and height, per color
        n_colors = len(colors)
        top = centers[:n_colors] - row_height / 2
        bottom = top + row_height
        corners = np.stack(
            [
                np.stack([np.zeros(n_colors), top], axis=1),
                np.stack([np.full(n_colors, x_size), top], axis=1),
                np.stack([np.full(n_colors, x_size), bottom], axis=1),
                np.stack([np.zeros(n_colors), bottom], axis=1),
            ],
            axis=1,
        )
        first = np.arange(n_colors) * 4
        faces = np.concatenate(
            [
                np.stack([first, first + 1, first + 2], axis=1),
                np.stack([first, first + 2, first + 3], axis=1),
            ]
        )
        self.swatches.set_data(
            vertices=corners.reshape(-1, 2),
            faces=faces,
            face_colors=np.concatenate([colors, colors]),
        )

        # borders to make sure the swatches are visible
        sides = corners[:, [0, 1, 1, 2, 2, 3, 3, 0]]
        self.swatch_borders.set_data(
            pos=sides.reshape(-1, 2), color=foreground_color
        )

        margin = x_size * 0.2
        self.labels.text = labels
        self.labels.pos = np.stack(
            [np.full(n_rows, x_size + margin), centers], axis=1
        )
        self.labels.color = foreground_color

        width, _ = self.labels.get_width_height()
        return width + margin, text_height

    def set_cmap(self, cmap: VispyColormap) -> None:
        self.img.cmap = cmap

    def set_gamma(self, gamma: float) -> None:
        self.img.gamma = gamma

    def set_gl_state(self, *args: Any, **kwargs: Any) -> None:
        self.img.set_gl_state(*args, **kwargs)
        self.swatches.set_gl_state(*args, **kwargs)

    def set_size(self, size: tuple[float, float]) -> None:
        self.img.transform.scale = size[0], size[1] / self._texture_size
        self.box.transform.scale = size
        self.ticks.transform.scale = size

    def set_ticks_and_get_text_size(
        self,
        tick_length: float,
        font_size: float,
        clim: tuple[float, float],
        color: ColorValue,
    ) -> tuple[float, float]:
        # offset everything down by half the height of the font
        # so we don't spill at the top with the tick text
        for visual in (self.img, self.box, self.ticks):
            visual.transform.translate = (0, font_size / 2)

        self.box.set_data(color=color)
        self.ticks.axis_color = color
        self.ticks.text_color = color
        self.ticks.tick_color = color
        self.ticks.tick_font_size = font_size
        self.ticks.major_tick_length = tick_length
        self.ticks.minor_tick_length = tick_length / 2
        self.ticks.domain = clim

        text = self.ticks._text
        self.ticks._update_subvisuals()  # triggers computing of the tick labels

        width, _ = text.get_width_height()
        return width + self.ticks.tick_label_margin, text.get_line_height()

    def _set_clipper(self, node: Node, clipper: Clipper) -> None:
        """Propagate clipper to child visuals.

        ColorBar is just a Node (not VisualNode) so it doesn't have the filter
        attach/detach logic; using Compound instead of Node is an alternative
        that doesn't require these extra tricks, but has other issues (due to
        our parenting hijacking) which are more complex to solve.
        """
        for child in self.children:
            child._set_clipper(node, clipper)
