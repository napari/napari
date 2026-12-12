import numpy as np
import pandas as pd
import pytest

from napari._tests.utils import assert_colors_equal
from napari.layers import Labels
from napari.layers.utils.color_encoding import (
    ColorEncoding,
    ColorEncodingType,
    ConstantColorEncoding,
    DirectColorEncoding,
    ManualColorEncoding,
    NominalColorEncoding,
    QuantitativeColorEncoding,
    _convert_color_encoding,
    _default_color_cycle,
)
from napari.layers.utils.style_encoding import _get_current_style_value


def make_features_with_no_columns(*, num_rows) -> pd.DataFrame:
    return pd.DataFrame({}, index=range(num_rows))


@pytest.fixture
def features() -> pd.DataFrame:
    return pd.DataFrame(
        {
            'class': ['a', 'b', 'c'],
            'confidence': [0.5, 1, 0],
            'custom_colors': ['red', 'green', 'cyan'],
        }
    )


def test_constant_call_with_no_rows():
    features = make_features_with_no_columns(num_rows=0)
    encoding = ConstantColorEncoding(constant='red')

    values = encoding(features)

    assert_colors_equal(values, 'red')


def test_constant_call_with_some_rows():
    features = make_features_with_no_columns(num_rows=3)
    encoding = ConstantColorEncoding(constant='red')

    values = encoding(features)

    assert_colors_equal(values, 'red')


def test_manual_call_with_no_rows():
    features = make_features_with_no_columns(num_rows=0)
    array = ['red', 'green', 'cyan']
    default = 'yellow'
    encoding = ManualColorEncoding(array=array, default=default)

    values = encoding(features)

    assert_colors_equal(values, [])


def test_manual_call_with_fewer_rows():
    features = make_features_with_no_columns(num_rows=2)
    array = ['red', 'green', 'cyan']
    default = 'yellow'
    encoding = ManualColorEncoding(array=array, default=default)

    values = encoding(features)

    assert_colors_equal(values, ['red', 'green'])


def test_manual_call_with_same_rows():
    features = make_features_with_no_columns(num_rows=3)
    array = ['red', 'green', 'cyan']
    default = 'yellow'
    encoding = ManualColorEncoding(array=array, default=default)

    values = encoding(features)

    assert_colors_equal(values, ['red', 'green', 'cyan'])


def test_manual_with_more_rows():
    features = make_features_with_no_columns(num_rows=4)
    array = ['red', 'green', 'cyan']
    default = 'yellow'
    encoding = ManualColorEncoding(array=array, default=default)

    values = encoding(features)

    assert_colors_equal(values, ['red', 'green', 'cyan', 'yellow'])


def test_direct(features):
    encoding = DirectColorEncoding(feature='custom_colors')
    values = encoding(features)
    assert_colors_equal(values, list(features['custom_colors']))


def test_direct_with_missing_feature(features):
    encoding = DirectColorEncoding(feature='not_class')
    with pytest.raises(KeyError):
        encoding(features)


def test_nominal_with_dict_colormap(features):
    colormap = {'a': 'red', 'b': 'yellow', 'c': 'green'}
    encoding = NominalColorEncoding(
        feature='class',
        colormap=colormap,
    )

    values = encoding(features)

    assert_colors_equal(values, ['red', 'yellow', 'green'])


def test_nominal_with_dict_cycle(features):
    colormap = ['red', 'yellow', 'green']
    encoding = NominalColorEncoding(
        feature='class',
        colormap=colormap,
    )

    values = encoding(features)

    assert_colors_equal(values, ['red', 'yellow', 'green'])


def test_nominal_with_missing_feature(features):
    colormap = {'a': 'red', 'b': 'yellow', 'c': 'green'}
    encoding = NominalColorEncoding(feature='not_class', colormap=colormap)
    with pytest.raises(KeyError):
        encoding(features)


def test_quantitative_with_colormap_name(features):
    colormap = 'gray'
    encoding = QuantitativeColorEncoding(
        feature='confidence', colormap=colormap
    )

    values = encoding(features)

    assert_colors_equal(values, [[c] * 3 for c in features['confidence']])


def test_quantitative_with_colormap_values(features):
    colormap = ['black', 'red']
    encoding = QuantitativeColorEncoding(
        feature='confidence', colormap=colormap
    )
    values = encoding(features)
    assert_colors_equal(values, [[c, 0, 0] for c in features['confidence']])


def test_quantitative_with_contrast_limits(features):
    colormap = 'gray'
    encoding = QuantitativeColorEncoding(
        feature='confidence',
        colormap=colormap,
        contrast_limits=(0, 2),
    )

    values = encoding(features)

    assert encoding.contrast_limits == (0, 2)
    assert_colors_equal(values, [[c / 2] * 3 for c in features['confidence']])


def test_quantitative_with_missing_feature(features):
    colormap = 'gray'
    encoding = QuantitativeColorEncoding(
        feature='not_confidence', colormap=colormap
    )

    with pytest.raises(KeyError):
        encoding(features)


def test_validate_from_named_color():
    argument = 'red'
    expected = ConstantColorEncoding(constant=argument)

    actual = ColorEncoding.validate(argument)

    assert actual == expected


def test_validate_from_sequence():
    argument = ['red', 'green', 'cyan']
    expected = ManualColorEncoding(array=argument)

    actual = ColorEncoding.validate(argument)

    assert actual == expected


def test_validate_from_constant_dict():
    constant = 'yellow'
    argument = {'constant': constant}
    expected = ConstantColorEncoding(constant=constant)

    actual = ColorEncoding.validate(argument)

    assert actual == expected


def test_validate_from_manual_dict():
    array = ['red', 'green', 'cyan']
    default = 'yellow'
    argument = {'array': array, 'default': default}
    expected = ManualColorEncoding(array=array, default=default)

    actual = ColorEncoding.validate(argument)

    assert actual == expected


def test_validate_from_direct_dict():
    feature = 'class'
    argument = {'feature': feature}
    expected = DirectColorEncoding(feature=feature)

    actual = ColorEncoding.validate(argument)

    assert actual == expected


def test_validate_from_nominal_dict():
    feature = 'class'
    colormap = ['red', 'green', 'cyan']
    argument = {'feature': feature, 'colormap': colormap}
    expected = NominalColorEncoding(
        feature=feature,
        colormap=colormap,
    )

    actual = ColorEncoding.validate(argument)

    assert actual == expected


def test_validate_from_quantitative_dict(features):
    feature = 'confidence'
    colormap = 'gray'
    contrast_limits = (0, 2)
    argument = {
        'feature': feature,
        'colormap': colormap,
        'contrast_limits': contrast_limits,
    }
    expected = QuantitativeColorEncoding(
        feature=feature,
        colormap=colormap,
        contrast_limits=contrast_limits,
    )

    actual = ColorEncoding.validate(argument)

    assert actual == expected


def test_validate_from_dict_with_encoding_type():
    encoding = ColorEncoding.validate(
        {
            'encoding_type': 'quantitative',
            'feature': 'confidence',
            'colormap': 'gray',
        }
    )

    assert isinstance(encoding, QuantitativeColorEncoding)


def test_validate_from_dict_with_deprecated_encoding_type():
    with pytest.warns(FutureWarning, match="Use 'quantitative' instead"):
        encoding = ColorEncoding.validate(
            {
                'encoding_type': 'QuantitativeColorEncoding',
                'feature': 'confidence',
                'colormap': 'gray',
            }
        )

    assert isinstance(encoding, QuantitativeColorEncoding)


def test_get_current_style_value(features):
    defaults = features.iloc[:1]

    constant = ConstantColorEncoding(constant='red')
    assert_colors_equal(_get_current_style_value(constant, defaults), 'red')

    manual = ManualColorEncoding(array=['red', 'green'], default='blue')
    assert_colors_equal(_get_current_style_value(manual, defaults), 'blue')

    direct = DirectColorEncoding(feature='custom_colors')
    assert_colors_equal(_get_current_style_value(direct, defaults), 'red')


def test_encoding_types():
    assert ConstantColorEncoding(constant='red').encoding_type == 'constant'
    assert ColorEncodingType.feature_mapped_types() == {
        ColorEncodingType.DIRECT,
        ColorEncodingType.NOMINAL,
        ColorEncodingType.QUANTITATIVE,
    }


def test_patch_keeps_fields_of_the_same_type(features):
    encoding = QuantitativeColorEncoding(
        feature='confidence', colormap='gray', contrast_limits=(0, 2)
    )

    patched = _convert_color_encoding(
        encoding, features, features.iloc[:1], colormap='magma'
    )

    assert patched is not encoding
    assert patched.colormap.name == 'magma'
    assert patched.contrast_limits == (0, 2)


def test_patch_resets_mappings_of_a_different_feature(features):
    encoding = NominalColorEncoding(
        feature='class',
        colormap={'colormap': {'a': 'red'}, 'fallback_color': ['blue']},
    )

    patched = _convert_color_encoding(
        encoding, features, features.iloc[:1], feature='custom_colors'
    )

    assert patched.colormap.colormap == {}
    assert_colors_equal(
        patched.colormap.fallback_color.values, _default_color_cycle()
    )


def test_patch_to_nominal_uses_a_categorical_feature(features):
    encoding = ConstantColorEncoding(constant='red')
    features = features[['confidence', 'class']]
    features.loc[3] = [np.nan, 'a']

    patched = _convert_color_encoding(
        encoding, features, features.iloc[:1], encoding_type='nominal'
    )

    assert patched.feature == 'class'
    colors = patched(features)
    assert len(np.unique(colors[:3], axis=0)) == 3
    assert_colors_equal(colors[3], colors[0])


def test_default_color_cycle_matches_labels():
    labels = Labels(np.zeros((1, 1), dtype=int))

    assert_colors_equal(
        _default_color_cycle(), labels.colormap.map(np.arange(1, 50))
    )


def test_patch_to_manual_keeps_the_colors(features):
    encoding = NominalColorEncoding(
        feature='class', colormap=['red', 'green', 'blue']
    )
    encoding._apply(features)

    patched = _convert_color_encoding(
        encoding, features, features.iloc[:1], encoding_type='manual'
    )

    assert isinstance(patched, ManualColorEncoding)
    assert_colors_equal(patched.array, ['red', 'green', 'blue'])
    assert_colors_equal(patched.default, 'red')


def test_patch_to_feature_mapped_uses_the_current_color_as_fallback(features):
    encoding = ConstantColorEncoding(constant='red')

    patched = _convert_color_encoding(
        encoding,
        features,
        features.iloc[:1],
        encoding_type='quantitative',
        feature='confidence',
    )

    assert isinstance(patched, QuantitativeColorEncoding)
    assert patched.colormap.name == 'viridis'
    assert_colors_equal(patched.fallback, 'red')


def test_patch_guesses_the_type_from_the_feature(features):
    encoding = ConstantColorEncoding(constant='red')
    defaults = features.iloc[:1]

    by_class = _convert_color_encoding(
        encoding, features, defaults, feature='class'
    )
    by_confidence = _convert_color_encoding(
        encoding, features, defaults, feature='confidence'
    )

    assert by_class.encoding_type == 'nominal'
    assert by_confidence.encoding_type == 'quantitative'


def test_patch_errors(features):
    encoding = ConstantColorEncoding(constant='red')
    no_features = make_features_with_no_columns(num_rows=3)

    with pytest.raises(ValueError, match='requires at least one feature'):
        _convert_color_encoding(
            encoding, no_features, no_features, encoding_type='nominal'
        )
    with pytest.raises(TypeError, match='requires a numeric feature'):
        _convert_color_encoding(
            encoding,
            features,
            features.iloc[:1],
            encoding_type='quantitative',
            feature='class',
        )
    with pytest.raises(TypeError, match='requires a feature with color'):
        _convert_color_encoding(
            encoding,
            features,
            features.iloc[:1],
            encoding_type='direct',
            feature='class',
        )


def test_validate_from_nominal_dict_with_a_dict_colormap():
    encoding = ColorEncoding.validate(
        {'feature': 'class', 'colormap': {'a': 'red', 'b': 'blue'}}
    )

    assert isinstance(encoding, NominalColorEncoding)
