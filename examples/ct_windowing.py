"""
Segment air-filled regions on a chest CT
========================================

A CT window selects the range of Hounsfield units (HU) mapped to grayscale.
The wide lung window on the left shows detail in the air-filled lungs. The
narrower mediastinal window on the right shows differences between soft
tissues in the center of the chest. Both images show the same axial slice.
The contrast limits are the window level plus and minus half the window width.

Toggle the "Air-filled regions" labels layer to inspect the lung window
with and without the segmentation. Try changing the contrast limits of the
lung image. The labels stay fixed because they come from the original HU
values.

The slice is from the LIDC-IDRI collection (Armato et al., 2015),
https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX, available from The Cancer
Imaging Archive under CC BY 3.0 (https://creativecommons.org/licenses/by/3.0/).

.. tags:: visualization-basic, layers, analysis
"""

import numpy as np
import pooch
import pydicom
from pydicom.pixels import apply_modality_lut
from skimage.measure import label
from skimage.segmentation import clear_border

import napari

slice_path = pooch.retrieve(
    url=(
        'https://services.cancerimagingarchive.net/nbia-api/services/v1/getSingleImage'
        '?SeriesInstanceUID=1.3.6.1.4.1.14519.5.2.1.6279.6001.179049373636438705059720603192'
        '&SOPInstanceUID=1.3.6.1.4.1.14519.5.2.1.6279.6001.135156800731029909386852815043'
    ),
    known_hash='sha256:7a300c01f1faf4dded1afb6ee9124ae50bd9def76d0a8798cb23010059914363',
    fname='lidc-idri-0001-chest-slice.dcm',
)
dataset = pydicom.dcmread(slice_path)
hu = apply_modality_lut(dataset.pixel_array, dataset)
spacing = tuple(map(float, dataset.PixelSpacing))

# Exclude low-density regions connected to the image border (outside air).
regions = label(clear_border(hu < -400))
# On this slice, removing small components leaves two air-filled regions.
sizes = np.bincount(regions.ravel())
regions[sizes[regions] < 1000] = 0

viewer = napari.Viewer()
viewer.add_image(
    hu,
    name='Lung',
    contrast_limits=(-1350, 150),
    scale=spacing,
    units='mm',
)
viewer.add_labels(
    regions,
    name='Air-filled regions',
    scale=spacing,
    units='mm',
    opacity=0.4,
)
viewer.add_image(
    hu,
    name='Mediastinum',
    contrast_limits=(-160, 240),
    scale=spacing,
    units='mm',
)

# Group the lung image and its labels in the first cell.
viewer.canvas.grid.shape = (1, 2)
viewer.canvas.grid.stride = 2
viewer.canvas.grid.enabled = True
viewer.fit_to_view()

if __name__ == '__main__':
    napari.run()
