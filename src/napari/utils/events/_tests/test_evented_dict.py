from unittest.mock import Mock

import pytest
from psygnal import EventedModel as PsygnalModel

from napari.utils.events import EmitterGroup, EventedModel
from napari.utils.events.containers import EventedDict


@pytest.fixture
def regular_dict():
    return {'A': 0, 'B': 1, 'C': 2, False: '3', 4: 5}


@pytest.fixture(params=[EventedDict])
def test_dict(request, regular_dict):
    test_dict = request.param(regular_dict)
    test_dict.events = Mock(wraps=test_dict.events)
    return test_dict


@pytest.mark.parametrize(
    'meth',
    [
        # METHOD, ARGS, EXPECTED EVENTS
        # primary interface
        ('__getitem__', ('A',), ()),  # read
        ('__setitem__', ('A', 3), ('changed',)),  # update
        ('__setitem__', ('D', 3), ('adding', 'added')),  # add new entry
        ('__delitem__', ('A',), ('removing', 'removed')),  # delete
        # inherited interface
        ('key', (3,), ()),
        ('clear', (), ('removing', 'removed') * 3),
        ('pop', ('B',), ('removing', 'removed')),
    ],
    ids=lambda x: x[0],
)
def test_dict_interface_parity(test_dict, regular_dict, meth):
    method_name, args, expected = meth
    test_dict_method = getattr(test_dict, method_name)
    assert test_dict == regular_dict
    if hasattr(regular_dict, method_name):
        regular_dict_method = getattr(regular_dict, method_name)
        assert test_dict_method(*args) == regular_dict_method(*args)
        assert test_dict == regular_dict
    else:
        test_dict_method(*args)  # smoke test

    for c, expect in zip(
        test_dict.events.call_args_list, expected, strict=False
    ):
        event = c.args[0]
        assert event.type == expect


def test_copy(test_dict, regular_dict):
    """Copying an evented dict should return a same-class evented dict."""
    new_test = test_dict.copy()
    assert len({type(k) for k in new_test}) >= 2, (
        'We want at least non-string keys to test edge cases'
    )

    new_reg = regular_dict.copy()
    assert id(new_test) != id(test_dict)
    assert new_test == test_dict
    assert tuple(new_test) == tuple(test_dict) == tuple(new_reg)
    test_dict.events.assert_not_called()


class E:
    def __init__(self) -> None:
        self.events = EmitterGroup(test=None)


def test_child_events():
    """Test that evented dicts bubble child events."""
    # create a random object that emits events
    e_obj = E()
    root = EventedDict()
    observed = []
    root.events.connect(lambda e: observed.append(e))
    root['A'] = e_obj
    e_obj.events.test(value='hi')
    obs = [(e.type, e.key, getattr(e, 'value', None)) for e in observed]
    expected = [
        ('adding', 'A', None),  # before we adding b into root
        ('added', 'A', e_obj),  # after b was added into root
        ('test', 'A', 'hi'),  # when e_obj emitted an event called "test"
    ]
    for o, e in zip(obs, expected, strict=False):
        assert o == e


def test_evented_dict_subclass():
    """Test that multiple inheritance maintains events from superclass."""

    class A:
        events = EmitterGroup(boom=None)

    class B(A, EventedDict):
        pass

    dct = B({'A': 1, 'B': 2})
    assert hasattr(dct, 'events')
    assert 'boom' in dct.events.emitters
    assert dct == {'A': 1, 'B': 2}


def test_callback_presence():
    """Verifies callback presence after connection and disconnection"""
    e_obj = E()
    root = EventedDict()
    mock = Mock()

    root['A'] = e_obj
    assert len(root.events.callbacks) == 0
    assert len(e_obj.events.test.callbacks) == 0

    root.events.connect(mock)
    assert len(root.events.callbacks) == 1
    assert len(e_obj.events.test.callbacks) == 1

    root.events.disconnect(mock)
    assert len(root.events.callbacks) == 0
    assert len(e_obj.events.test.callbacks) == 0


def test_child_events_after_replace():
    """Replacing a value re-wires child events to the new value only."""
    old, new = E(), E()
    root = EventedDict()
    mock = Mock()
    root.events.connect(mock)
    root['A'] = old
    root['A'] = new
    mock.reset_mock()

    old.events.test(value='old')
    mock.assert_not_called()

    new.events.test(value='new')
    mock.assert_called_once()
    assert mock.call_args.args[0].key == 'A'


@pytest.mark.parametrize('base', [EventedModel, PsygnalModel])
def test_replace_with_equal_evented_value(base):
    """An equal but distinct evented value must replace the old one."""

    class Model(base):
        x: int = 1

    old, new = Model(), Model()
    assert old == new
    root = EventedDict({'A': old})
    changed, child_events = Mock(), Mock()
    root.events.changed.connect(changed)
    root.events.connect(child_events)

    root['A'] = new
    assert root['A'] is new
    changed.assert_called_once()

    root['A'] = new
    changed.assert_called_once()

    child_events.reset_mock()
    old.x = 2
    child_events.assert_not_called()
    new.x = 3
    child_events.assert_called_once()


def test_replace_with_equal_plain_value():
    root = EventedDict({'A': [1]})
    mock = Mock()
    root.events.connect(mock)
    root['A'] = [1]
    mock.assert_not_called()


def test_child_event_key_of_equal_values():
    """Child events report the key of the emitting item, not an equal one."""

    class Model(EventedModel):
        x: int = 1

    root = EventedDict({'A': Model(), 'B': Model()})
    mock = Mock()
    root.events.connect(mock)

    root['A'].x = 2
    assert mock.call_args.args[0].key == 'A'
    root['B'].x = 2  # now equal to root['A']
    assert mock.call_args.args[0].key == 'B'
    assert root.key(Model(x=2)) == 'A'
