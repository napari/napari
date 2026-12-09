"""
Compare lung and mediastinal windows on a chest CT
==================================================

A CT window selects the range of Hounsfield units (HU) mapped to grayscale.
The wide lung window on the left shows detail in the air-filled lungs. The
narrower mediastinal window on the right shows differences between soft
tissues in the center of the chest. Both layers display the same axial slice.

Select either layer and adjust its contrast limits to explore the window.
The lower and upper limits are the window level minus and plus half its width.

The slice is from the LIDC-IDRI collection (Armato et al., 2015),
https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX, available from The Cancer
Imaging Archive under CC BY 3.0 (https://creativecommons.org/licenses/by/3.0/).

.. tags:: visualization-basic
"""

import pooch
import pydicom
from pydicom.pixels import apply_modality_lut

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

viewer = napari.Viewer()
for name, level, width in [('Lung', -600, 1500), ('Mediastinum', 40, 400)]:
    viewer.add_image(
        hu,
        name=name,
        contrast_limits=(level - width / 2, level + width / 2),
        scale=tuple(map(float, dataset.PixelSpacing)),
        units=('mm', 'mm'),
        colormap='gray',
    )

viewer.canvas.grid.shape = (1, 2)
viewer.canvas.grid.stride = 1  # Show one layer in each column.
viewer.canvas.grid.enabled = True
viewer.fit_to_view()

if __name__ == '__main__':
    napari.run()
