"""Leaf cells: what one cell of a Unit can hold, and how cells are stored.

Every leaf of a Unit holds one value:

    kind     Python value               example
    word     a non-empty str            "hello", " ", ",", "\\n\\n"
    int      int (any size)             42, -7, 10**30
    bool     bool                       True
    colour   Colour (r, g, b[, a])      Colour.parse("#ff8800")
    unorm    float 0.0 … 1.0            0.25
    empty    None                       padding, or an explicit gap

Text becomes words with `tokenize`: runs of letters/digits, runs of whitespace, and single
punctuation marks or symbols, so `"".join(tokenize(t)) == t` for any text.

Strings are always words: "#ff8800" is a word, `Colour.parse("#ff8800")` is a colour.

`pack` / `unpack` store a sequence of cells as compact bytes (the body of a .unit file whose
cells are not plain text); runs of empty or repeated cells take a few bytes.
"""
from __future__ import annotations

import numbers
import re
import struct
import sys
from typing import NamedTuple

TOKEN = re.compile(r"\w+|\s+|[^\w\s]")


def tokenize(text: str) -> list:
    """Text as word cells; joining them gives the text back."""
    return list(map(sys.intern, TOKEN.findall(text)))


class WordCounter:
    """Counts the words of text fed in pieces, as if it were tokenized whole.

    A word may continue across pieces ("hel" + "lo"), so the last one stays pending until
    the next piece shows whether it goes on. `last_cell` is the index of the first word of
    the latest piece (the word it extends, if it continues one).
    """

    __slots__ = ("words", "pending", "last_cell")

    def __init__(self):
        self.words = 0      # words completed before the pending one
        self.pending = ""   # the last word, which the next piece may extend
        self.last_cell = 0

    def feed(self, text: str) -> int:
        """Count `text`; returns `last_cell`."""
        if text:
            words = TOKEN.findall(self.pending + text)
            merged = bool(self.pending) and len(words[0]) > len(self.pending)
            self.last_cell = self.words + (0 if merged or not self.pending else 1)
            self.words += len(words) - 1
            self.pending = words[-1]
        return self.last_cell

    @property
    def count(self) -> int:
        return self.words + bool(self.pending)


class Colour(NamedTuple):
    """An RGB(A) colour cell; `str()` gives #rrggbb (or #rrggbbaa when not opaque)."""
    r: int
    g: int
    b: int
    a: int = 255

    @classmethod
    def parse(cls, text: str) -> Colour:
        """'#rgb', '#rrggbb' or '#rrggbbaa' (the '#' optional)."""
        h = text.strip().lstrip("#")
        if len(h) == 3:
            h = "".join(c * 2 for c in h)
        if len(h) not in (6, 8) or not re.fullmatch(r"[0-9a-fA-F]+", h):
            raise ValueError(f"not a hex colour: {text!r}")
        return cls(*(int(h[i:i + 2], 16) for i in range(0, len(h), 2)))

    @property
    def hex(self) -> str:
        h = f"#{self.r:02x}{self.g:02x}{self.b:02x}"
        return h if self.a == 255 else h + f"{self.a:02x}"

    def __str__(self) -> str:
        return self.hex

    def __repr__(self) -> str:
        return f"Colour({self.hex!r})"


def colour(value) -> Colour:
    """A Colour from a hex string, an (r, g, b[, a]) sequence or a Colour."""
    if isinstance(value, str):
        return Colour.parse(value)
    return check(Colour(*value))


KINDS = ("word", "int", "bool", "colour", "unorm", "empty")


def kind(value) -> str:
    """The kind of a cell value: word, int, bool, colour, unorm or empty."""
    if value is None:
        return "empty"
    if isinstance(value, str):
        return "word"
    if isinstance(value, bool):  # before int: bool is a subclass of int
        return "bool"
    if isinstance(value, Colour):
        return "colour"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "unorm"
    raise TypeError(f"not a cell value: {value!r}")


def check(value):
    """`value` as a valid cell (numpy scalars become Python values); raises if it can't be one."""
    if value is None or type(value) in (str, bool, int):
        if value == "":
            raise ValueError("a word cell cannot be empty")
        return value
    if type(value) is float:                       # the common unorm case, without the numbers ABCs
        if not 0.0 <= value <= 1.0:                # also rejects nan
            raise ValueError(f"unorm cells hold 0.0-1.0, got {value}")
        return value
    if isinstance(value, Colour):
        if not all(isinstance(c, numbers.Integral) and 0 <= c <= 255 for c in value):
            raise ValueError(f"colour channels must be 0-255, got {tuple(value)}")
        return Colour(*map(int, value))
    if isinstance(value, str):
        return check(str(value))
    if getattr(getattr(value, "dtype", None), "kind", None) == "b":  # numpy booleans
        return bool(value)
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        v = float(value)
        if not 0.0 <= v <= 1.0:  # also rejects nan
            raise ValueError(f"unorm cells hold 0.0-1.0, got {value}")
        return v
    raise TypeError(f"a cell holds a word, int, bool, Colour, float 0-1 or None, not {value!r}")


def same(a, b) -> bool:
    """Cell equality that keeps kinds apart (1, True and 1.0 are different cells)."""
    return a == b and type(a) is type(b)


def key(cells) -> tuple:
    """A hashable, kind-aware form of a cell sequence (for ==, hash and dict keys)."""
    return tuple((type(c), c) for c in cells)


def to_json(value):
    """A JSON-safe form: colours become {"colour": "#rrggbb"}; the rest is JSON already."""
    return {"colour": value.hex} if isinstance(value, Colour) else value


def from_json(value):
    if isinstance(value, dict):
        return Colour.parse(value["colour"])
    return check(value)


# --- binary cells --------------------------------------------------------------
# tag byte, then payload. Varints are unsigned LEB128; ints are zigzag varints.

_EMPTY, _WORD, _INT, _FALSE, _TRUE, _RGB, _RGBA, _UNORM, _REPEAT = range(9)


def _varint(n: int, out: bytearray):
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return


def _read_varint(data, i: int):
    n = shift = 0
    while True:
        b = data[i]
        i += 1
        n |= (b & 0x7F) << shift
        if b < 0x80:
            return n, i
        shift += 7


def _pack_one(c, out: bytearray):
    if isinstance(c, str):
        b = c.encode("utf-8")
        out.append(_WORD)
        _varint(len(b), out)
        out += b
    elif isinstance(c, bool):
        out.append(_TRUE if c else _FALSE)
    elif isinstance(c, Colour):
        if c.a == 255:
            out.append(_RGB)
            out += bytes(c[:3])
        else:
            out.append(_RGBA)
            out += bytes(c)
    elif isinstance(c, int):
        out.append(_INT)
        _varint(c << 1 if c >= 0 else (-c << 1) - 1, out)
    elif isinstance(c, float):
        out.append(_UNORM)
        out += struct.pack("<d", c)
    else:
        raise TypeError(f"not a cell value: {c!r}")


class Packer:
    """Streams cells to bytes; runs of empty or repeated cells are stored once with a count."""

    def __init__(self):
        self._prev, self._run, self._empty = None, 0, 0

    def feed(self, cells) -> bytes:
        out = bytearray()
        append, words = out.append, _WORD_BYTES
        prev, run, empty = self._prev, self._run, self._empty
        for c in cells:
            if c is None:
                if run:
                    append(_REPEAT)
                    _varint(run, out)
                    run = 0
                empty += 1
                continue
            if empty:
                append(_EMPTY)
                _varint(empty, out)
                empty, prev = 0, None
            if prev is not None and c == prev[0] and type(c) is type(prev[0]):   # same(), inlined
                run += 1
                continue
            if run:
                append(_REPEAT)
                _varint(run, out)
                run = 0
            if type(c) is str:                       # words, the usual cell: their bytes cached
                b = words.get(c)
                if b is None:
                    raw = c.encode("utf-8")
                    head = bytearray([_WORD])
                    _varint(len(raw), head)
                    b = bytes(head) + raw
                    if len(words) < 65536:
                        words[c] = b
                out += b
            elif type(c) is int:
                z = c << 1 if c >= 0 else (-c << 1) - 1      # zigzag
                if z < 0x80:                                  # one byte: the usual small int
                    append(_INT)
                    append(z)
                else:
                    append(_INT)
                    _varint(z, out)
            else:
                _pack_one(c, out)
            prev = (c,)
        self._prev, self._run, self._empty = prev, run, empty
        return bytes(out)

    def _flush_run(self, out: bytearray):
        if self._run:
            out.append(_REPEAT)
            _varint(self._run, out)
            self._run = 0

    def close(self) -> bytes:
        out = bytearray()
        self._flush_run(out)
        if self._empty:  # trailing empties are padding: they are implied by the depth
            self._empty = 0
        return bytes(out)


_WORD_BYTES: dict = {}     # word -> its packed bytes (tag, length, UTF-8), for the commonest words


def pack(cells) -> bytes:
    p = Packer()
    return p.feed(cells) + p.close()


def iter_unpack(data):
    """The cells of `pack` bytes one by one (any bytes-like object, such as an mmap), so a
    very long Unit can be streamed without holding all its cells."""
    i, n, last = 0, len(data), None
    while i < n:
        tag = data[i]
        i += 1
        if tag == _EMPTY:
            count, i = _read_varint(data, i)
            for _ in range(count):
                yield None
            continue
        if tag == _REPEAT:
            count, i = _read_varint(data, i)
            for _ in range(count):
                yield last
            continue
        if tag == _WORD:
            size, i = _read_varint(data, i)
            last = sys.intern(bytes(data[i:i + size]).decode("utf-8"))
            i += size
        elif tag == _INT:
            z, i = _read_varint(data, i)
            last = z >> 1 if not z & 1 else -((z + 1) >> 1)
        elif tag == _FALSE:
            last = False
        elif tag == _TRUE:
            last = True
        elif tag == _RGB:
            last = Colour(*data[i:i + 3])
            i += 3
        elif tag == _RGBA:
            last = Colour(*data[i:i + 4])
            i += 4
        elif tag == _UNORM:
            last = struct.unpack_from("<d", data, i)[0]
            i += 8
        else:
            raise ValueError(f"bad cell tag {tag} at byte {i - 1}")
        yield last


def unpack(data: bytes) -> list:
    """The cells `pack` wrote (without the trailing empty cells, which it leaves out)."""
    out = []
    append, intern, words = out.append, sys.intern, {}
    i, n, last = 0, len(data), None
    while i < n:
        tag = data[i]
        i += 1
        if tag == _WORD:
            size = data[i]
            if size < 0x80:
                i += 1
            else:
                size, i = _read_varint(data, i)
            raw = data[i:i + size]
            last = words.get(raw)
            if last is None:
                last = words[raw] = intern(raw.decode("utf-8"))
            i += size
        elif tag == _REPEAT or tag == _EMPTY:
            count, i = _read_varint(data, i)
            out.extend([last if tag == _REPEAT else None] * count)
            continue
        elif tag == _INT:
            z = data[i]
            if z < 0x80:
                i += 1
            else:
                z, i = _read_varint(data, i)
            last = z >> 1 if not z & 1 else -((z + 1) >> 1)
        elif tag == _FALSE:
            last = False
        elif tag == _TRUE:
            last = True
        elif tag == _RGB:
            last = Colour(data[i], data[i + 1], data[i + 2])
            i += 3
        elif tag == _RGBA:
            last = Colour(data[i], data[i + 1], data[i + 2], data[i + 3])
            i += 4
        elif tag == _UNORM:
            last = struct.unpack_from("<d", data, i)[0]
            i += 8
        else:
            raise ValueError(f"bad cell tag {tag} at byte {i - 1}")
        append(last)
    return out


# --- version-1 cells -------------------------------------------------------------
# .unit files before format 2 held one character per cell, with typed values stored as
# Private Use Area characters. They are read back as one cell per character.

_V1_INT, _V1_FALSE, _V1_TRUE, _V1_EMPTY, _V1_UNORM = 0xE000, 0xE010, 0xE011, 0xE0FF, 0xE100


def encode_v1(value) -> str:
    """One character for a cell, as format 1 stored it: single-character words as themselves,
    ints 0-5, bools, unorms (256 levels) and empty cells as Private Use Area characters.

    Raises ValueError for cells one character cannot hold (longer words, other ints, colours).
    """
    if value is None:
        return chr(_V1_EMPTY)
    if isinstance(value, str):
        if len(value) != 1:
            raise ValueError(f"the word {value!r} is not one character")
        return value
    if isinstance(value, bool):
        return chr(_V1_TRUE if value else _V1_FALSE)
    if isinstance(value, int) and not isinstance(value, Colour) and 0 <= value <= 5:
        return chr(_V1_INT + value)
    if isinstance(value, float):
        return chr(_V1_UNORM + round(value * 255))
    raise ValueError(f"{value!r} does not fit one character")


def decode_v1(char: str):
    """The value a version-1 cell character stood for."""
    o = ord(char)
    if _V1_INT <= o <= _V1_INT + 5:
        return o - _V1_INT
    if o == _V1_FALSE:
        return False
    if o == _V1_TRUE:
        return True
    if o == _V1_EMPTY:
        return None
    if _V1_UNORM <= o < _V1_UNORM + 256:
        return (o - _V1_UNORM) / 255
    return char

