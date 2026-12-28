"""
Edge detection filters
======================

Compare three edge detection filters from scikit-image (Sobel, Scharr and
Canny) side by side, using grid mode to show each result in its own viewbox.
Sobel and Scharr look almost the same here; Scharr is more accurate on
diagonal edges.

.. tags:: visualization-basic, analysis
"""

from skimage import data, feature, filters

import napari

# load a grayscale test image
image = data.camera()

# Sobel and Scharr return the gradient magnitude (a float image)
sobel_edges = filters.sobel(image)
scharr_edges = filters.scharr(image)

# Canny returns a boolean image: True where an edge was found
canny_edges = feature.canny(image, sigma=2)

viewer = napari.Viewer()
viewer.add_image(image, name='original')
viewer.add_image(sobel_edges, name='sobel')
viewer.add_image(scharr_edges, name='scharr')
viewer.add_image(canny_edges, name='canny')

# show each layer in its own viewbox, arranged in a 2x2 grid
viewer.canvas.grid.enabled = True

# zoom out so that each viewbox shows its full image
viewer.fit_to_view()

if __name__ == '__main__':
    napari.run()
