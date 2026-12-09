import pytest

from napari.components.viewer_model import prune_kwargs

TEST_KWARGS = {
    'scale': (0.75, 1),
    'blending': 'translucent',
    'edge_color': 'red',
    'border_color': 'blue',
    'z_index': 20,
    'edge_width': 2,
    'border_width': 1,
    'face_color': 'white',
    'multiscale': False,
    'name': 'name',
    'extra_kwarg': 'never_included',
}

EXPECTATIONS = [
    (
        'image',
        {
            'scale': (0.75, 1),
            'blending': 'translucent',
            'multiscale': False,
            'name': 'name',
        },
    ),
    (
        'labels',
        {
            'scale': (0.75, 1),
            'multiscale': False,
            'name': 'name',
            'blending': 'translucent',
        },
    ),
    (
        'points',
        {
            'scale': (0.75, 1),
            'blending': 'translucent',
            'border_color': 'blue',
            'border_width': 1,
            'face_color': 'white',
            'name': 'name',
        },
    ),
    (
        'shapes',
        {
            'scale': (0.75, 1),
            'border_color': 'blue',
            'edge_color': 'red',
            'z_index': 20,
            'border_width': 1,
            'edge_width': 2,
            'face_color': 'white',
            'name': 'name',
            'blending': 'translucent',
        },
    ),
    (
        'vectors',
        {
            'scale': (0.75, 1),
            'edge_color': 'red',
            'edge_width': 2,
            'name': 'name',
            'blending': 'translucent',
        },
    ),
    (
        'surface',
        {'blending': 'translucent', 'scale': (0.75, 1), 'name': 'name'},
    ),
]

ids = [i[0] for i in EXPECTATIONS]


@pytest.mark.parametrize(('label_type', 'expectation'), EXPECTATIONS, ids=ids)
def test_prune_kwargs(label_type, expectation):
    assert prune_kwargs(TEST_KWARGS, label_type) == expectation


def test_prune_kwargs_raises():
    with pytest.raises(ValueError, match='Invalid layer_type'):
        prune_kwargs({}, 'nonexistent_layer_type')


def test_prune_kwargs_keeps_deprecated_constructor_args():
    # hidden from the signature of add_points, but still accepted
    assert prune_kwargs({'n_dimensional': True}, 'points') == {
        'n_dimensional': True
    }
