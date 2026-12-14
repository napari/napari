from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from vispy.gloo import IndexBuffer, VertexBuffer
from vispy.scene.visuals import create_visual_node
from vispy.visuals import Visual

if TYPE_CHECKING:
    from vispy.visuals.visual import VisualView

_VERTEX_SHADER = """
// The vertices carry no positions: each has only an index (a_idx) and a
// color, and the position is computed here from the `center` uniform.
// Each axis is drawn as two half-lines, one per direction from the center,
// and each half-line is a quad of 4 vertices. The index is decoded into
// `axis` (0, 1 or 2), `side` (which half-line, -1 or 1), `outer` (0 at the
// center, 1 at the far end) and `across` (which edge of the quad, -1 or 1).
// `outer` is used to output the half-line's extremity far past the screen so
// the line looks infinite, and `across` to give the line a thickness in
// screen pixels. The central gap is cut out (antialiased) in the fragment
// shader.
// Lines are drawn as triangles because GL_LINES widths other than 1 are
// not supported on all platforms (e.g: macOS core profile, ANGLE).

attribute float a_idx;  // int attributes not working, so we use a float
attribute vec4 a_color;  // one color per axis, repeated for each vertex

varying vec2 v_center;
varying vec4 v_color;
varying float v_across;  // signed distance from the line center, in pixels

void main()
{
    v_color = a_color;

    int idx = int(a_idx);
    int axis = idx / 8;
    float outer = mod(float(idx), 2.0);
    float across = (int(mod(float(idx / 2), 2.0)) == 0) ? -1.0 : 1.0;
    float side = (int(mod(float(idx / 4), 2.0)) == 0) ? -1.0 : 1.0;

    vec3 direction =
        axis == 0 ? vec3(side, 0, 0) :
        axis == 1 ? vec3(0, side, 0) :
                    vec3(0, 0, side);

    vec4 center = $visual_to_render(vec4($center, 1));
    vec4 dir_clip = $visual_to_render(vec4(direction, 0));

    // direction of the axis on screen at the center, i.e. the derivative of
    // the perspective-divided position along the axis. Using only
    // dir_clip.xy would be wrong under perspective projection.
    vec2 axis_dir = dir_clip.xy * center.w - center.xy * dir_clip.w;

    if (length(axis_dir) < 1e-5 * abs(center.w))
    {
        // very small, so we're basically looking straight down this axis; we drop
        // it by putting it outside of the clip range (cannot discard in vertex)
        gl_Position = vec4(-2, -2, 0, 1);
        return;
    }

    // pass the center position in ndc coordinates to the fragment shader
    vec2 center_ndc = (center.xy / center.w);
    v_center = center_ndc;

    float extent = 5.0;  // should be enough to always go out of screen

    // far end of the half-line
    vec2 end_ndc;
    if (dir_clip.w > 1e-6)
    {
        // under perspective, the end of the axis that moves away from the
        // camera does not go to infinity on screen: it converges to the
        // vanishing point, and nothing must be drawn past it
        end_ndc = dir_clip.xy / dir_clip.w;
    }
    else
    {
        // far past the screen edge in the direction of the axis
        end_ndc = center_ndc + normalize(axis_dir) * extent;
    }
    vec2 pos = mix(center_ndc, end_ndc, outer);

    // offset the vertex perpendicular to the line on screen. This must be
    // computed in pixels, because ndc are stretched by the canvas aspect.
    // The quad is padded by one physical pixel on each side so the edges
    // can be antialiased in the fragment shader.
    vec2 axis_px = normalize(axis_dir * $canvas_size);
    vec2 normal_px = vec2(-axis_px.y, axis_px.x);
    float half_thickness = $thickness / 2.0 + 1.0 / $pixel_ratio;
    v_across = across * half_thickness;
    // ndc span 2 units over the canvas size
    pos += normal_px * v_across * 2.0 / $canvas_size;

    // Depth along the line, so the lines are correctly in front of or behind
    // each other (and the rest of the scene). In ndc, depth is affine in
    // screen position along a projected line (both share the same 1/w), with
    // slope dz/ds = (dir.z * center.w - center.z * dir.w) / |axis_dir| per ndc
    // unit along the line, so interpolating it linearly is exact. Overlapping
    // translucent lines must also be drawn back to front: the half-lines are
    // sorted by this same slope in CrosshairVisual._prepare_draw.
    vec2 along = normalize(axis_dir);
    float dz_ds =
        (dir_clip.z * center.w - center.z * dir_clip.w) / length(axis_dir);
    float depth = center.z / center.w + dot(pos - center_ndc, along) * dz_ds;

    gl_Position = vec4(pos, depth, 1.0);
}
"""

_FRAGMENT_SHADER = """
varying vec2 v_center;
varying vec4 v_color;
varying float v_across;

void main() {
    // gl_FragCoord is in physical pixels; $canvas_size is logical pixels
    vec2 screen_pos = gl_FragCoord.xy / $pixel_ratio;
    vec2 center_px = (v_center * 0.5 + 0.5) * $canvas_size;
    float dist_from_center = length(screen_pos - center_px);

    // antialias the edges of the line and of the circular gap over one
    // physical pixel; fragments inside the gap get no coverage
    float edge = ($thickness / 2.0 - abs(v_across)) * $pixel_ratio + 0.5;
    float gap_edge = (dist_from_center - $gap / 2.0) * $pixel_ratio + 0.5;
    float alpha = clamp(edge, 0.0, 1.0) * clamp(gap_edge, 0.0, 1.0);
    if (alpha <= 0.0) {
        discard;
    }
    gl_FragColor = vec4(v_color.rgb, v_color.a * alpha);
}
"""


class CrosshairVisual(Visual):
    """Crosshair visual with a central gap.

    Displays an "infinite" 3D crosshair around a central point, with
    a circular gap around the center defined in screen pixels. Lines
    are drawn as screen-aligned quads, so their thickness (in screen pixels)
    is consistent across platforms.
    """

    def __init__(self) -> None:
        super().__init__(vcode=_VERTEX_SHADER, fcode=_FRAGMENT_SHADER)
        # 2 half-lines per axis, each a quad of 4 vertices (2 triangles)
        self.shared_program['a_idx'] = VertexBuffer(
            np.arange(24, dtype=np.float32)
        )
        self._half_line_order = np.arange(6)
        self._index_buffer = IndexBuffer(self._indices(self._half_line_order))
        self._draw_mode = 'triangles'
        self.position = np.array((0, 0, 0))
        self.color = np.array((1, 1, 1, 1))
        self.gap = 20
        self.thickness = 2

    @property
    def position(self) -> np.ndarray:
        return self._position

    @position.setter
    def position(self, value: np.ndarray) -> None:
        self._position = np.array(value, dtype=np.float32)
        self.shared_program.vert['center'] = self._position
        self.update()

    @property
    def color(self) -> np.ndarray:
        return self._color

    @color.setter
    def color(self, value: np.ndarray) -> None:
        """A single RGBA color, or one RGBA color per axis (x, y, z)."""
        self._color = np.array(value, dtype=np.float32)
        per_axis = np.broadcast_to(self._color, (3, 4))
        # 8 vertices per axis
        self.shared_program['a_color'] = VertexBuffer(
            np.repeat(per_axis, 8, axis=0).astype(np.float32)
        )
        self.update()

    @property
    def gap(self) -> float:
        return self._gap

    @gap.setter
    def gap(self, value: float) -> None:
        self._gap = float(value)
        self.shared_program.frag['gap'] = self._gap
        self.update()

    @property
    def thickness(self) -> float:
        """Thickness of the lines, in screen pixels."""
        return self._thickness

    @thickness.setter
    def thickness(self, value: float) -> None:
        self._thickness = float(value)
        self.shared_program.vert['thickness'] = self._thickness
        self.shared_program.frag['thickness'] = self._thickness
        self.update()

    def _prepare_transforms(self, view: VisualView | None = None) -> None:
        if view is not None:
            view.view_program.vert['visual_to_render'] = (
                view.transforms.get_transform('visual', 'render')
            )

    @staticmethod
    def _indices(half_line_order: np.ndarray) -> np.ndarray:
        """Triangle indices drawing the half-lines in the given order."""
        quad = np.array([0, 1, 2, 1, 3, 2], dtype=np.uint32)
        return np.concatenate(
            [quad + 4 * int(i) for i in half_line_order]
        ).astype(np.uint32)

    def _sort_half_lines(self, view: VisualView) -> None:
        """Draw the half-lines back to front.

        All half-lines start at the center, at the same depth, so two that
        overlap on screen go in the same direction from it, and the one whose
        depth increases faster along the screen is behind the other along
        their whole overlap. Sorting by that slope (as computed in the vertex
        shader) is therefore an exact back to front order, so translucent
        lines blend correctly over each other instead of being hidden by the
        depth written by a line in front.
        """
        tr = view.transforms.get_transform('visual', 'render')
        center = tr.map(np.append(self._position, 1).astype(float))
        # half-line i is axis i // 2, towards side -1 (even i) or +1 (odd i)
        directions = np.zeros((6, 4))
        directions[np.arange(6), np.arange(6) // 2] = np.tile([-1, 1], 3)
        dirs = tr.map(directions)
        axis_dir = dirs[:, :2] * center[3] - center[:2] * dirs[:, 3:4]
        length = np.linalg.norm(axis_dir, axis=1)
        dz_ds = (dirs[:, 2] * center[3] - center[2] * dirs[:, 3]) / np.where(
            length > 0, length, 1
        )
        order = np.argsort(-dz_ds, kind='stable')
        if not np.array_equal(order, self._half_line_order):
            self._half_line_order = order
            self._index_buffer.set_data(self._indices(order))

    def _prepare_draw(self, view: VisualView | None = None) -> None:
        """This method is called immediately before each draw.

        The *view* argument indicates which view is about to be drawn.
        """
        if view is not None:
            self._sort_half_lines(view)
            px_scale = self.transforms.pixel_scale
            for shader in (self.shared_program.vert, self.shared_program.frag):
                shader['canvas_size'] = view.canvas.size
                shader['pixel_ratio'] = px_scale


Crosshair = create_visual_node(CrosshairVisual)
