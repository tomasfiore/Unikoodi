"""Typed leaf cells: integers 0-5, booleans and unorms as single characters.

A Unit is a string, and every leaf cell is one character. Typed values are stored as
characters from Unicode's Private Use Area, which ordinary text never uses, so a Unit can
mix text and values freely and every Unit operation (paths, branches, diff/patch, files,
hashing) keeps working unchanged:

    value                 character          notes
    int 0 … 5             U+E000 … U+E005    exactly the six integers 0-5
    bool False / True     U+E010 / U+E011
    unorm 0.0 … 1.0       U+E100 … U+E1FF    256 levels: stored as round(v * 255), read as k / 255
    None (empty cell)     U+E0FF             an explicit empty cell inside the text
    any other character   itself            text

Padding past the end of a Unit's text also reads as None.

    >>> from unikoodi import Unit
    >>> u = Unit.from_values([3, True, 0.5, "a", None])
    >>> u.values()[:5]
    [3, True, 0.5019607843137255, 'a', None]
    >>> u.depth(), u.value((2,))
    (1, 0.5019607843137255)
"""
from __future__ import annotations

INT_BASE, INT_MAX = 0xE000, 5
BOOL_FALSE, BOOL_TRUE = 0xE010, 0xE011
EMPTY = 0xE0FF
UNORM_BASE, UNORM_LEVELS = 0xE100, 256


def encode(value) -> str:
    """The single character that stores `value` (int 0-5, bool, unorm float, None, or a character)."""
    if value is None:
        return chr(EMPTY)
    if isinstance(value, bool):  # before int: bool is a subclass of int
        return chr(BOOL_TRUE if value else BOOL_FALSE)
    if isinstance(value, int):
        if not 0 <= value <= INT_MAX:
            raise ValueError(f"integer cells hold 0-{INT_MAX}, got {value}")
        return chr(INT_BASE + value)
    if isinstance(value, float):
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"unorm cells hold 0.0-1.0, got {value}")
        return chr(UNORM_BASE + round(value * (UNORM_LEVELS - 1)))
    if isinstance(value, str) and len(value) == 1:
        return value  # a text character, or an already-encoded cell
    raise TypeError(f"a cell holds an int 0-{INT_MAX}, bool, float 0-1, None or one character, "
                    f"not {value!r}")


def decode(char: str):
    """The value a cell character stores: int, bool, float, None, or the character itself."""
    o = ord(char)
    if INT_BASE <= o <= INT_BASE + INT_MAX:
        return o - INT_BASE
    if o == BOOL_FALSE:
        return False
    if o == BOOL_TRUE:
        return True
    if o == EMPTY:
        return None
    if UNORM_BASE <= o < UNORM_BASE + UNORM_LEVELS:
        return (o - UNORM_BASE) / (UNORM_LEVELS - 1)
    return char


def kind(char: str) -> str:
    """"int", "bool", "unorm", "empty" or "char"."""
    o = ord(char)
    if INT_BASE <= o <= INT_BASE + INT_MAX:
        return "int"
    if o in (BOOL_FALSE, BOOL_TRUE):
        return "bool"
    if o == EMPTY:
        return "empty"
    if UNORM_BASE <= o < UNORM_BASE + UNORM_LEVELS:
        return "unorm"
    return "char"


def is_typed(char: str) -> bool:
    return kind(char) != "char"


def encode_all(values) -> str:
    return "".join(encode(v) for v in values)
