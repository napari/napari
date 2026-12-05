from __future__ import annotations

from typing import TYPE_CHECKING, Literal, TypeAlias

import numpy as np
from vispy.color import Colormap as VispyColormap
from vispy.geometry import MeshData
from vispy.visuals.filters import TextureFilter

from napari._vispy.layers.base import VispyBaseLayer
from napari._vispy.utils.qt_font import FontInfo
from napari._vispy.visuals.surface import SurfaceVisual
from napari.utils.colormaps.colormap_utils import _napari_cmap_to_vispy

if TYPE_CHECKING:
    from napari.layers import Surface

Vector3: TypeAlias = np.ndarray[tuple[Literal[3]], np.dtype[np.floating]]


class VispySurfaceLayer(VispyBaseLayer):
    """Vispy view for the surface layer.

    View is based on the vispy mesh node and uses default values for
    lighting direction and lighting color. More information can be found
    here https://github.com/vispy/vispy/blob/main/vispy/visuals/mesh.py
    """

    layer: Surface
    node: SurfaceVisual

    def __init__(self, layer, font_info: FontInfo, **kwargs) -> None:
        node = SurfaceVisual(font_info=font_info)
        self._texture_filter = None
        self._light_direction = np.array((1.0, 1.0, 1.0))
        self._meshdata = None
        super().__init__(layer, node, font_info=font_info, **kwargs)

        self.layer.events.colormap.connect(self._on_colormap_change)
        self.layer.events.contrast_limits.connect(
            self._on_contrast_limits_change
        )
        self.layer.events.gamma.connect(self._on_gamma_change)
        self.layer.events.shading.connect(self._on_shading_change)
        self.layer.events.texture.connect(self._on_texture_change)
        self.layer.events.texcoords.connect(self._on_texture_change)

        self.layer.wireframe.events.visible.connect(
            self._on_wireframe_visible_change
        )
        self.layer.wireframe.events.width.connect(
            self._on_wireframe_width_change
        )
        self.layer.wireframe.events.color.connect(
            self._on_wireframe_color_change
        )
        self.layer.normals.face.events.connect(self._on_face_normals_change)
        self.layer.normals.vertex.events.connect(
            self._on_vertex_normals_change
        )

        self.reset()
        self._on_data_change()

    def _on_data_change(self) -> None:
        vertices = None
        faces = None
        vertex_values = None
        vertex_colors = None
        if len(self.layer._view_vertices) and len(self.layer._view_faces):
            # Offsetting so pixels now centered
            # coerce to float to solve vispy/vispy#2007
            # reverse order to get zyx instead of xyz
            vertices = np.asarray(
                self.layer._view_vertices[:, ::-1], dtype=np.float32
            )
            # due to above xyz>zyx, also reverse order of faces to fix
            # handedness of normals
            faces = self.layer._view_faces[:, ::-1]

            vertex_values = self.layer._view_vertex_values
            vertex_colors = self.layer._view_vertex_colors

        # making sure the vertex data is 3D prevents shape errors with
        # attached filters, instead of trying to attach/detach each time
        if vertices is not None and vertices.shape[-1] == 2:
            vertices = np.pad(
                vertices,
                ((0, 0), (0, 1)),
                mode='constant',
                constant_values=0,
            )
        assert vertices is None or vertices.shape[-1] == 3

        self.node.set_data(
            vertices=vertices,
            faces=faces,
            vertex_values=vertex_values,
            vertex_colors=vertex_colors,
        )
        # disable normals in 2D to avoid shape errors
        if self.layer._slice_input.ndisplay == 2:
            self._meshdata = MeshData()
        else:
            self._meshdata = self.node.mesh_data
            self._use_precomputed_normals(vertices, faces)
        self._on_face_normals_change()
        self._on_vertex_normals_change()

        self._on_texture_change()
        self._on_shading_change()

        self.node.update()

        # Call to update order of translation values with new dims:
        self._on_matrix_change()

    def _use_precomputed_normals(self, vertices, faces) -> None:
        """Take normals and per-corner arrays computed off the Qt thread
        for exactly this mesh.

        Streamed surfaces (``napari.experimental._lodstone_meshes``) compute
        them as vispy would, for the vertices and faces they publish; vispy
        otherwise derives them here when the shading is set, which takes
        seconds for millions of faces.
        """
        hint = getattr(self.layer, '_precomputed_normals', None)
        if hint is None or vertices is None or faces is None:
            return
        # kept while it matches: the node can be given the same mesh again
        (
            source_vertices,
            source_faces,
            face_normals,
            vertex_normals,
            corners,
            corner_normals,
        ) = hint
        data = self.layer.data
        if (
            data[0] is not source_vertices
            or data[1] is not source_faces
            or vertices.shape != source_vertices.shape
            or faces.shape != source_faces.shape
            or not np.array_equal(
                vertices[[0, -1]], source_vertices[[0, -1], ::-1]
            )
            or not np.array_equal(faces[[0, -1]], source_faces[[0, -1], ::-1])
        ):
            return
        meshdata = self._meshdata
        if meshdata is None:
            return
        meshdata._face_normals = face_normals
        meshdata._vertex_normals = vertex_normals
        meshdata._vertices_indexed_by_faces = corners
        meshdata._vertex_normals_indexed_by_faces = corner_normals

    def _on_texture_change(self) -> None:
        """Update or apply the texture filter"""
        # texture images need to be flipped (np.flipud) because of how OpenGL
        # expects the texture data to be ordered in memory we flip them here
        # when setting up the TextureFilter so napari users can load images
        # for textures normally
        # https://registry.khronos.org/OpenGL-Refpages/gl4/html/glTexImage2D.xhtml
        has_tex = (
            self.layer.texture is not None
            and self.layer.texcoords is not None
            and self.layer._slicing_state._view_texcoords is not None
        )
        if has_tex and self._texture_filter is None:
            self._texture_filter = TextureFilter(
                np.flipud(self.layer.texture),  # pyrefly: ignore [no-matching-overload]
                self.layer._view_texcoords,
            )
            self.node.attach(self._texture_filter)
        elif has_tex:
            self._texture_filter.texture = np.flipud(self.layer.texture)  # pyrefly: ignore [missing-attribute, no-matching-overload]
            self._texture_filter.texcoords = self.layer._view_texcoords  # pyrefly: ignore [missing-attribute]

        if self._texture_filter is not None:
            self._texture_filter.enabled = has_tex
            self.node.update()

    def _on_colormap_change(self) -> None:
        if self.layer.gamma != 1:
            # when gamma!=1, we instantiate a new colormap with 256 control
            # points from 0-1
            colors = self.layer.colormap.map(
                np.linspace(0, 1, 256) ** self.layer.gamma
            )
            cmap = VispyColormap(colors)
        else:
            cmap = _napari_cmap_to_vispy(self.layer.colormap)
        if self.layer._slice_input.ndisplay == 3:
            self.node.view_program['texture2D_LUT'] = (
                cmap.texture_lut() if (hasattr(cmap, 'texture_lut')) else None
            )
        self.node.cmap = cmap

    def _on_contrast_limits_change(self) -> None:
        self.node.clim = self.layer.contrast_limits

    def _on_gamma_change(self) -> None:
        self._on_colormap_change()

    def _on_shading_change(self) -> None:
        shading = (
            None
            if self.layer.shading == 'none'
            or self.layer._slice_input.ndisplay == 2
            else self.layer.shading
        )
        if not self.node.mesh_data.is_empty():
            self.node.shading = shading
            self._on_view_direction_change()
        self.node.update()

    def _on_wireframe_visible_change(self) -> None:
        self.node.wireframe_filter.enabled = self.layer.wireframe.visible
        self.node.update()

    def _on_wireframe_width_change(self) -> None:
        self.node.wireframe_filter.width = self.layer.wireframe.width
        self.node.update()

    def _on_wireframe_color_change(self) -> None:
        self.node.wireframe_filter.color = self.layer.wireframe.color
        self.node.update()

    def _on_face_normals_change(self) -> None:
        self.node.face_normals.visible = self.layer.normals.face.visible
        if self.node.face_normals.visible:
            self.node.face_normals.set_data(
                self._meshdata,
                length=self.layer.normals.face.length,
                color=self.layer.normals.face.color,
                width=self.layer.normals.face.width,
                primitive='face',
            )

    def _on_vertex_normals_change(self) -> None:
        self.node.vertex_normals.visible = self.layer.normals.vertex.visible
        if self.node.vertex_normals.visible:
            self.node.vertex_normals.set_data(
                self._meshdata,
                length=self.layer.normals.vertex.length,
                color=self.layer.normals.vertex.color,
                width=self.layer.normals.vertex.width,
                primitive='vertex',
            )

    def _on_view_direction_change(
        self, view: Vector3 | None = None, up: Vector3 | None = None
    ) -> None:
        if view is not None and up is not None:
            # TODO: this is not working well with axis flip, something is afoot
            # combine to get light behind the camera on the top right
            self._light_direction = up - view + np.cross(up, view)
        if (
            self.node.shading_filter is not None
            and self._meshdata._vertices is not None  # pyrefly: ignore [missing-attribute]
        ):
            self.node.shading_filter.light_dir = self._light_direction

    def reset(self, event=None) -> None:
        super().reset()
        self._on_colormap_change()
        self._on_contrast_limits_change()
        self._on_shading_change()
        self._on_texture_change()
        self._on_wireframe_visible_change()
        self._on_wireframe_width_change()
        self._on_wireframe_color_change()
        self._on_face_normals_change()
        self._on_vertex_normals_change()
