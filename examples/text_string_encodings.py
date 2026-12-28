"""
Ways to set text strings
========================

Compare the four ways to give text to layer elements with the ``string``
key of the ``text`` argument. Each row below is its own points layer, with
the same points and the same ``features`` table; only ``string`` changes.

- a feature name, such as ``'name'``, shows that column as-is
- a string with ``{}`` fields, such as ``'{name}: {area:.1f}'``, is filled
  in for each element with its feature values (``{index}`` gives its row)
- a list of strings gives one text per element, in order, ignoring features
- ``{'constant': ...}`` gives every element the same text

.. tags:: visualization-basic
"""

import numpy as np

import napari

points = np.array([[0, 0], [0, 250], [0, 500]])
features = {
    'name': ['nucleus', 'mitochondria', 'vesicle'],
    'area': [52.25, 8.5, 1.125],
}

strings = {
    "'name'": 'name',
    "'{index}. {name}: {area:.1f}'": '{index}. {name}: {area:.1f}',
    "['first', 'second', 'third']": ['first', 'second', 'third'],
    "{'constant': 'same for all'}": {'constant': 'same for all'},
}

viewer = napari.Viewer()
for row, (layer_name, string) in enumerate(strings.items()):
    viewer.add_points(
        points,
        features=features,
        size=20,
        face_color='white',
        text={
            'string': string,
            'size': 12,
            'color': 'yellow',
            'translation': [-40, 0],  # place the text above each point
        },
        translate=[row * 150, 0],  # one row per layer
        name=layer_name,
    )

# Write each layer's ``string`` value at the start of its row, using a
# list of strings on points that are not drawn.
viewer.add_points(
    [[row * 150, -450] for row in range(len(strings))],
    size=0,
    text={'string': list(strings), 'size': 12, 'color': 'white'},
    name='row labels',
)

viewer.reset_view(margin=0.3)  # leave room for the text around the points

if __name__ == '__main__':
    napari.run()
