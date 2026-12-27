"""
nD shapes with text
===================

Label shapes in a 3D volume with text.

Each shape gets a value in ``features``. The ``text`` argument turns that
value into a label, using a format string, and sets its size, color and
position relative to the shape.

.. tags:: visualization-nD
"""
from skimage import data

import napari

blobs = data.binary_blobs(
    length=100, blob_size_fraction=0.05, n_dim=3, volume_fraction=0.03, rng=0
).astype(float)

viewer = napari.Viewer(ndisplay=3)
viewer.add_image(blobs, name='blobs', opacity=0.3)

# One square on each of three z planes, given as (z, y, x) corners.
z_planes = [10, 50, 90]
squares = [
    [[z, 20, 20], [z, 20, 80], [z, 80, 80], [z, 80, 20]] for z in z_planes
]

features = {'z_index': z_planes}
text = {
    'string': 'z = {z_index}',  # napari fills {z_index} with each shape's value from features
    'size': 20,
    'color': 'yellow',
    'anchor': 'center',
}

viewer.add_shapes(
    squares,
    shape_type='rectangle',
    edge_color='yellow',
    edge_width=1.5,
    face_color='transparent',
    features=features,
    text=text,
    name='planes',
    # draw shapes and labels on top, so the volume never hides them
    blending='translucent_no_depth',
)

# Tilt the camera so the three planes are seen at different depths.
viewer.scene.camera.angles = (0, 30, 60)
viewer.fit_to_view()

if __name__ == '__main__':
    napari.run()
