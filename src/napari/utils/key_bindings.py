"""Key combinations are represented in the form ``[modifier-]key``,
e.g. ``a``, ``Control-c``, or ``Control-Alt-Delete``.
Valid modifiers are Control, Alt, Shift, and Meta.

Letters will always be read as upper-case.
Due to the native implementation of the key system, Shift pressed in
certain key combinations may yield inconsistent or unexpected results.
Therefore, it is not recommended to use Shift with non-letter keys. On OSX,
Control is swapped with Meta such that pressing Command reads as Control.

Special keys include Shift, Control, Alt, Meta, Up, Down, Left, Right,
PageUp, PageDown, Insert, Delete, Home, End, Escape, Backspace, F1,
F2, F3, F4, F5, F6, F7, F8, F9, F10, F11, F12, Space, Enter, and Tab

Functions take in only one argument: the parent that the function
was bound to.

By default, all functions are assumed to work on key presses only,
but can be denoted to work on release too by separating the function
into two statements with the yield keyword::

    @viewer.bind_key('h')
    def hello_world(viewer):
        # on key press
        viewer.status = 'hello world!'

        yield

        # on key release
        viewer.status = 'goodbye world :('

To create a keymap that will block others, ``bind_key(..., ...)```.
"""

from __future__ import annotations

import inspect
import time
from collections import ChainMap
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from types import EllipsisType, MethodType
from typing import TYPE_CHECKING, Any, ClassVar, TypeVar, overload

from app_model.types import KeyBinding, KeyCode, KeyMod
from typing_extensions import Sentinel
from vispy.util import keys

if TYPE_CHECKING:
    from collections.abc import Generator

    from vispy.app.canvas import KeyEvent

KeyBindingLike = KeyBinding | str | int
_KeymapFunction = Callable[..., Any]

# ``...`` as a key: catch-all for keys no keymap binds; hides later keymaps.
_WildcardKey = EllipsisType
# ``...`` as a value: the key does nothing and later keymaps never see it.
_Blocker = EllipsisType

_KeymapKey = KeyBinding | _WildcardKey
_KeymapValue = _KeymapFunction | _Blocker
Keymap = MutableMapping[_KeymapKey, _KeymapValue]
# a TypeVar, since Mapping is invariant in its key and rejects dict[str, ...]
_KeyLike = TypeVar('_KeyLike', bound=KeyBindingLike | _WildcardKey)

_F = TypeVar('_F', bound=_KeymapValue | None)

KEY_SUBS: dict[str, str] = {
    'Super': 'Meta',
    'Command': 'Meta',
    'Cmd': 'Meta',
    'Control': 'Ctrl',
    'Option': 'Alt',
}


_UNDEFINED = Sentinel('_UNDEFINED')

_VISPY_SPECIAL_KEYS: list[keys.Key] = [
    keys.SHIFT,
    keys.CONTROL,
    keys.ALT,
    keys.META,
    keys.UP,
    keys.DOWN,
    keys.LEFT,
    keys.RIGHT,
    keys.PAGEUP,
    keys.PAGEDOWN,
    keys.INSERT,
    keys.DELETE,
    keys.HOME,
    keys.END,
    keys.ESCAPE,
    keys.BACKSPACE,
    keys.F1,
    keys.F2,
    keys.F3,
    keys.F4,
    keys.F5,
    keys.F6,
    keys.F7,
    keys.F8,
    keys.F9,
    keys.F10,
    keys.F11,
    keys.F12,
    keys.SPACE,
    keys.ENTER,
    keys.TAB,
]

_VISPY_MODS: dict[keys.Key, KeyMod] = {
    keys.CONTROL: KeyMod.CtrlCmd,
    keys.SHIFT: KeyMod.Shift,
    keys.ALT: KeyMod.Alt,
    keys.META: KeyMod.WinCtrl,
}

# TODO: add this to app-model instead
KeyBinding.__hash__ = lambda self: hash(str(self))


def _coerce_keymap(
    keymap: Mapping[_KeyLike, _KeymapValue],
) -> dict[_KeymapKey, _KeymapValue]:
    """Copy a keymap, coercing every key but the wildcard to a KeyBinding."""
    return {
        k if isinstance(k, EllipsisType) else coerce_keybinding(k): v
        for k, v in keymap.items()
    }


def coerce_keybinding(key_bind: KeyBindingLike) -> KeyBinding:
    """Convert a keybinding-like object to a KeyBinding.

    Parameters
    ----------
    key_bind : keybinding-like
        Object to coerce.

    Returns
    -------
    key_bind : KeyBinding
        Object as KeyBinding.
    """
    if isinstance(key_bind, str):
        for k, v in KEY_SUBS.items():
            key_bind = key_bind.replace(k, v)

    return KeyBinding.validate(key_bind)


@overload
def bind_key(
    keymap: Keymap,
    key_bind: KeyBindingLike | _WildcardKey,
    func: _UNDEFINED = ...,
    *,
    overwrite: bool = ...,
) -> Callable[[_F], _F]: ...


@overload
def bind_key(
    keymap: Keymap,
    key_bind: KeyBindingLike | _WildcardKey,
    func: _KeymapValue | None,
    *,
    overwrite: bool = ...,
) -> _KeymapValue | None: ...


def bind_key(
    keymap: Keymap,
    key_bind: KeyBindingLike | _WildcardKey,
    func: _KeymapValue | _UNDEFINED | None = _UNDEFINED,
    *,
    overwrite: bool = False,
) -> Callable[[_F], _F] | _KeymapValue | None:
    """Bind a key combination to a keymap.

    Parameters
    ----------
    keymap : Keymap
        Keymap to modify.
    key_bind : keybinding-like or ...
        Key combination.
        ``...`` acts as a wildcard if no key combinations can be matched
        in the keymap (this will overwrite all key combinations
        further down the lookup chain).
    func : callable, None, or ...
        Callable to bind to the key combination.
        If ``None`` is passed, unbind instead.
        ``...`` acts as a blocker, effectively unbinding the key
        combination for all keymaps further down the lookup chain.
    overwrite : bool, keyword-only, optional
        Whether to overwrite the key combination if it already exists.

    Returns
    -------
    unbound : callable, None, or ...
        If ``func`` is given, what was previously bound to ``key_bind``,
        if anything. If ``func`` is omitted, a decorator that binds the
        function it wraps and returns it.

    Notes
    -----
    Key combinations are represented in the form ``[modifier-]key``,
    e.g. ``a``, ``Control-c``, or ``Control-Alt-Delete``.
    Valid modifiers are Control, Alt, Shift, and Meta.

    Letters will always be read as upper-case.
    Due to the native implementation of the key system, Shift pressed in
    certain key combinations may yield inconsistent or unexpected results.
    Therefore, it is not recommended to use Shift with non-letter keys. On OSX,
    Control is swapped with Meta such that pressing Command reads as Control.

    Special keys include Shift, Control, Alt, Meta, Up, Down, Left, Right,
    PageUp, PageDown, Insert, Delete, Home, End, Escape, Backspace, F1,
    F2, F3, F4, F5, F6, F7, F8, F9, F10, F11, F12, Space, Enter, and Tab

    Functions take in only one argument: the parent that the function
    was bound to.

    By default, all functions are assumed to work on key presses only,
    but can be denoted to work on release too by separating the function
    into two statements with the yield keyword::

        @viewer.bind_key('h')
        def hello_world(viewer):
            # on key press
            viewer.status = 'hello world!'

            yield

            # on key release
            viewer.status = 'goodbye world :('

    To create a keymap that will block others, ``bind_key(..., ...)```.
    """
    if func is _UNDEFINED:

        def inner(func: _F) -> _F:
            bind_key(keymap, key_bind, func, overwrite=overwrite)
            return func

        return inner

    key: _KeymapKey = (
        key_bind
        if isinstance(key_bind, EllipsisType)
        else coerce_keybinding(key_bind)
    )

    if func is not None and key in keymap and not overwrite:
        raise ValueError(
            f"keybinding {key!s} already used! specify 'overwrite=True' to bypass this check"
        )

    unbound = keymap.pop(key, None)

    if func is not None:
        if func is not Ellipsis and not callable(func):
            raise TypeError("'func' must be a callable")
        keymap[key] = func

    return unbound


def _vispy_to_appmodel_mods(modifiers: Sequence[keys.Key]) -> KeyMod:
    keymod = KeyMod.NONE

    for key in modifiers:
        keymod |= _VISPY_MODS[key]

    return keymod


def _appmodel_to_vispy_mods(keymod: KeyMod) -> list[keys.Key]:
    modifiers = []

    for key, val in _VISPY_MODS.items():
        if val in keymod:
            modifiers.append(key)

    return modifiers


def _vispy2appmodel(event: KeyEvent) -> KeyBinding:
    key: str = event.key.name
    modifiers: Sequence[keys.Key] = event.modifiers
    cond: Callable[[keys.Key], bool]

    if len(key) == 1 and key.isalpha():  # it's a letter
        key = key.upper()
        cond = lambda m: True  # noqa: E731
    elif key in _VISPY_SPECIAL_KEYS:
        # remove redundant information i.e. an output of 'Shift-Shift'
        cond = lambda m: m != key  # noqa: E731
    else:
        # Shift is consumed to transform key

        # bug found on OSX: Command will cause Shift to not
        # transform the key so do not consume it
        # note: 'Control' is OSX Command key
        cond = lambda m: m != 'Shift' or 'Control' in modifiers  # noqa: E731

    kb: int = KeyCode.from_string(KEY_SUBS.get(key, key))

    for mod in filter(lambda m: m in modifiers and cond(m), _VISPY_MODS):
        kb |= _VISPY_MODS[mod]

    return coerce_keybinding(kb)


class KeybindingDescriptor:
    """Descriptor which transforms ``func`` into a method with the first
    argument bound to ``class_keymap`` or ``keymap`` depending on if it was
    called from the class or the instance, respectively.

    Parameters
    ----------
    func : callable
        Function to bind.
    """

    def __init__(self, func: _KeymapFunction) -> None:
        self.__func__ = func

    def __get__(
        self, instance: KeymapProvider | None, cls: type[KeymapProvider]
    ) -> MethodType:
        keymap = instance.keymap if instance is not None else cls.class_keymap
        return MethodType(self.__func__, keymap)


class KeymapProvider:
    """Mix-in to add keymap functionality.

    Attributes
    ----------
    class_keymap : dict
        Class keymap.
    keymap : dict
        Instance keymap.
    """

    class_keymap: ClassVar[Keymap]

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._keymap: Keymap = {}

    @property
    def keymap(self) -> Keymap:
        return self._keymap

    @keymap.setter
    def keymap(self, value: Mapping[_KeyLike, _KeymapValue]) -> None:
        self._keymap = _coerce_keymap(value)

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)

        if 'class_keymap' not in cls.__dict__:
            # if in __dict__, was defined in class and not inherited
            cls.class_keymap = {}
        else:
            cls.class_keymap = _coerce_keymap(cls.class_keymap)

    bind_key = KeybindingDescriptor(bind_key)


def _bind_keymap(
    keymap: Keymap, instance: object
) -> dict[_KeymapKey, _KeymapValue]:
    """Bind all functions in a keymap to an instance.

    Parameters
    ----------
    keymap : dict
        Keymap to bind.
    instance : object
        Instance to bind to.

    Returns
    -------
    bound_keymap : dict
        Keymap with functions bound to the instance.
    """
    bound_keymap: dict[_KeymapKey, _KeymapValue] = {
        key: func
        if isinstance(func, EllipsisType)
        else MethodType(func, instance)
        for key, func in keymap.items()
    }
    return bound_keymap


class KeymapHandler:
    """Handle key mapping and calling functionality.

    Attributes
    ----------
    keymap_providers : list of KeymapProvider
        Classes that provide the keymaps for this class to handle.
    """

    def __init__(self) -> None:
        self._key_release_generators: dict[
            str,
            Generator[None, None, None] | tuple[Callable[[], Any], float],
        ] = {}
        self.keymap_providers: list[KeymapProvider] = []

    @property
    def keymap_chain(
        self,
    ) -> ChainMap[_KeymapKey, _KeymapValue]:
        """collections.ChainMap: Chain of keymaps from keymap providers."""
        maps: list[Keymap] = []

        for parent in self.keymap_providers:
            maps.append(_bind_keymap(parent.keymap, parent))
            # For parent and superclasses add inherited keybindings
            for cls in parent.__class__.__mro__:
                if hasattr(cls, 'class_keymap'):
                    maps.append(_bind_keymap(cls.class_keymap, parent))

        return ChainMap(*maps)

    @property
    def active_keymap(self) -> dict[_KeymapKey, _KeymapFunction]:
        """dict: Active keymap, created by resolving the keymap chain."""
        active_keymap = self.keymap_chain
        keymaps = active_keymap.maps

        for i, keymap in enumerate(keymaps):
            if Ellipsis in keymap:  # catch-all key
                # trim all keymaps after catch-all
                active_keymap = ChainMap(*keymaps[: i + 1])
                break

        active_keymap_final = {
            k: func
            for k, func in active_keymap.items()
            if func is not Ellipsis
        }

        return active_keymap_final

    def press_key(self, key_bind: KeyBindingLike) -> bool:
        """Simulate a key press to activate a keybinding.

        Parameters
        ----------
        key_bind : keybinding-like
            Key combination.
        """
        key_bind = coerce_keybinding(key_bind)
        keymap = self.active_keymap
        if key_bind in keymap:
            func = keymap[key_bind]
        elif Ellipsis in keymap:  # catch-all
            func = keymap[...]
        else:
            return False

        if func is Ellipsis:  # blocker
            return False
        if not callable(func):
            raise TypeError(f'expected {func} to be callable')

        generator_or_callback = func()

        key = str(key_bind.parts[-1].key)

        if inspect.isgeneratorfunction(func):
            try:
                next(generator_or_callback)  # call function
            except StopIteration:  # only one statement
                pass
            else:
                self._key_release_generators[key] = generator_or_callback
        if callable(generator_or_callback):
            self._key_release_generators[key] = (
                generator_or_callback,
                time.time(),
            )
        return True

    def release_key(self, key_bind: KeyBindingLike) -> bool:
        """Simulate a key release for a keybinding.

        Parameters
        ----------
        key_bind : keybinding-like
            Key combination.
        """
        from napari.settings import get_settings

        key_bind = coerce_keybinding(key_bind)
        key = str(key_bind.parts[-1].key)
        try:
            # pop so the pending-hold check in on_key_press sees exactly the
            # holds whose release side has not yet run
            val = self._key_release_generators.pop(key)
            # val could be callback function with time to check
            # if it should be called or generator that need to make
            # additional step on key release
            if isinstance(val, tuple):
                callback, start = val
                if (
                    time.time() - start
                    > get_settings().application.hold_button_delay
                ):
                    callback()
            else:
                next(val)  # call function
        except KeyError:
            return False
        except StopIteration:
            pass
        return True

    def on_key_press(self, event: KeyEvent) -> None:
        """Called whenever key pressed in canvas.

        OS auto-repeat is delivered like any other press, so a held key
        repeats at the user's configured rate — matching how every desktop
        platform treats held keys. The one case a repeat is mechanically
        wrong is a hold-semantics binding (a generator, or a binding that
        returned a release callback) whose release side is still pending:
        re-entering the press body would clobber the stashed release state
        and reset the tap-vs-hold timing. Only those repeats are dropped.

        Parameters
        ----------
        event : vispy.app.canvas.KeyEvent
            The vispy key press event that triggered this method.
        """
        if event.key is None:
            # TODO determine when None key could be sent.
            return

        kb = _vispy2appmodel(event)

        if (
            event.native is not None
            and event.native.isAutoRepeat()
            and str(kb.parts[-1].key) in self._key_release_generators
        ):
            # a hold-semantics binding is in flight for this key; its press
            # body already ran and must not re-enter until release
            return

        event.handled = self.press_key(kb)

    def on_key_release(self, event: KeyEvent) -> None:
        """Called whenever key released in canvas.

        Parameters
        ----------
        event : vispy.app.canvas.KeyEvent
            The vispy key release event that triggered this method.
        """
        if event.key is None or (
            # on linux press down is treated as multiple press and release
            event.native is not None and event.native.isAutoRepeat()
        ):
            return
        kb = _vispy2appmodel(event)
        event.handled = self.release_key(kb)
