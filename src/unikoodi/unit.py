import hashlib
import json
import os

from . import cells as _cells
from .cells import Colour, tokenize

BRANCH = 5


class Unit:
    """A sequence of cells held as a 5-ary tree: every list has exactly five elements.

    Each leaf is one cell holding a value: a word, an int, a bool, a Colour, a unorm float
    (0.0-1.0) or None (see `unikoodi.cells`). Text becomes word cells:

        >>> Unit("Hello, world!").cells
        ('Hello', ',', ' ', 'world', '!')

    A tree of depth d holds 5**d cells; past the last cell it is padded with None. Cell i
    sits at the path of d digits 0-4 that spells i in base 5, outermost first.

    Units are immutable: every operation returns a new Unit, so one Unit can be shared
    safely between models, threads and dict keys.
    """

    __slots__ = ("_cells", "_chars", "_depth", "_key", "_text", "_istext")

    def __init__(self, text: str = ""):
        if not isinstance(text, str):
            raise TypeError("text must be a str; use Unit.from_values for other cells")
        self._init(tuple(tokenize(text)))
        object.__setattr__(self, "_text", text)
        object.__setattr__(self, "_istext", True)            # its cells are the words of text

    def _init(self, cells: tuple):
        end = len(cells)
        while end and cells[end - 1] is None:  # trailing empties are padding
            end -= 1
        cells = cells[:end] if end < len(cells) else cells
        object.__setattr__(self, "_cells", cells)
        object.__setattr__(self, "_chars", None)
        object.__setattr__(self, "_depth", self.depth_for(len(cells)))
        object.__setattr__(self, "_key", None)
        object.__setattr__(self, "_text", None)
        object.__setattr__(self, "_istext", None)

    @classmethod
    def _make(cls, cells) -> "Unit":
        """A Unit from cells that are already valid (no checks)."""
        u = cls.__new__(cls)
        u._init(tuple(cells))
        return u

    @classmethod
    def from_values(cls, values) -> "Unit":
        """A Unit whose cells are `values`: words, ints, bools, Colours, floats 0-1 or None."""
        return cls._make(_cells.check(v) for v in values)

    @classmethod
    def from_chars(cls, text: str) -> "Unit":
        """One cell per character, for grids drawn as characters and character-level models.

        The string is kept as it is and the cells are made only when asked for, so a grid of
        millions of characters costs no more than its string.
        """
        if not isinstance(text, str):
            raise TypeError("text must be a str")
        u = cls.__new__(cls)
        for name, value in (("_cells", None), ("_chars", text), ("_depth", cls.depth_for(len(text))),
                            ("_key", None), ("_text", text), ("_istext", None)):
            object.__setattr__(u, name, value)
        return u

    def __setattr__(self, name, value):
        raise AttributeError("Unit is immutable; operations return new Units")

    @property
    def cells(self) -> tuple:
        """The cells, without the padding after the last one."""
        if self._cells is None:
            object.__setattr__(self, "_cells", tuple(self._chars))
        return self._cells

    @property
    def text(self) -> str:
        """The word cells joined together; other cells are left out."""
        if self._text is None:
            object.__setattr__(self, "_text", "".join(c for c in self.cells if isinstance(c, str)))
        return self._text

    # --- addressing without a Unit ----------------------------------------
    # Paths are positions written in base 5, one digit per level, outermost first.

    @staticmethod
    def depth_for(length: int) -> int:
        """Smallest depth (at least 1) whose 5**depth cells hold `length` cells."""
        d, capacity = 1, BRANCH
        while capacity < length:
            d += 1
            capacity *= BRANCH
        return d

    @staticmethod
    def path_at(index: int, depth: int) -> tuple:
        """Path to cell `index` in a structure of `depth` levels."""
        if not 0 <= index < BRANCH ** depth:
            raise IndexError(f"index {index} out of range for depth {depth}")
        digits = []
        for _ in range(depth):
            index, r = divmod(index, BRANCH)
            digits.append(r)
        return tuple(reversed(digits))

    @staticmethod
    def index_at(path) -> int:
        """Cell index of the first cell under `path` (a full path gives that cell)."""
        index = 0
        for step in path:
            if not 0 <= step < BRANCH:
                raise IndexError(f"path step {step} must be 0-{BRANCH - 1}")
            index = index * BRANCH + step
        return index

    # --- structure ----------------------------------------------------------

    def depth(self) -> int:
        """Number of list levels needed to hold the cells (at least 1)."""
        return self._depth

    def _check_depth(self, depth: int | None) -> int:
        if depth is None:
            return self._depth
        if depth < self._depth:
            raise ValueError(f"depth {depth} is too small; the cells need {self._depth}")
        return depth

    def padded(self, depth: int | None = None) -> tuple:
        """The cells padded with None to exactly 5**depth (default: the smallest depth that fits)."""
        size = BRANCH ** self._check_depth(depth)
        return self.cells + (None,) * (size - len(self.cells))

    def to_nested(self, depth: int | None = None) -> list:
        """The cells as nested lists of length five, values at the leaves."""
        return self._build(self.padded(depth))

    @staticmethod
    def _build(cells) -> list:
        if len(cells) == BRANCH:
            return list(cells)
        size = len(cells) // BRANCH
        return [Unit._build(cells[i * size:(i + 1) * size]) for i in range(BRANCH)]

    @classmethod
    def from_nested(cls, nested: list) -> "Unit":
        """Rebuild a Unit from nested lists of five (trailing empty cells are padding)."""
        return cls.from_values(cls._flatten(nested))

    @staticmethod
    def _flatten(node) -> list:
        if not isinstance(node, list) or len(node) != BRANCH:
            raise ValueError("every list must have exactly five elements")
        if not any(isinstance(c, list) for c in node):
            return list(node)
        if not all(isinstance(c, list) for c in node):
            raise ValueError("a list holds either five lists or five cells")
        out = []
        for child in node:
            out.extend(Unit._flatten(child))
        return out

    # --- size -------------------------------------------------------------

    def capacity(self) -> int:
        """How many cells the structure holds at the current depth (5**depth)."""
        return BRANCH ** self._depth

    def free_space(self) -> int:
        """How many padding cells follow the last cell."""
        return self.capacity() - len(self.cells)

    # --- addressing ---------------------------------------------------------

    def path_of(self, index: int) -> tuple:
        """Path (one 0-4 digit per level, outermost first) to cell `index`."""
        return self.path_at(index, self._depth)

    def index_of(self, path) -> int:
        """Inverse of path_of: flat cell index for a full path."""
        if len(path) != self._depth:
            raise ValueError(f"path must have {self._depth} steps, got {len(path)}")
        return self.index_at(path)

    def span(self, path) -> tuple:
        """(start, size) of the cells under `path`; an empty path is the whole structure."""
        if len(path) > self._depth:
            raise IndexError("path is longer than the structure is deep")
        size = BRANCH ** (self._depth - len(path))
        return self.index_at(path) * size, size

    def cells_at(self, start: int, size: int) -> tuple:
        """Cells start..start+size, padded with None (cheap for huge Units)."""
        part = tuple(self._chars[start:start + size]) if self._cells is None else self._cells[start:start + size]
        return part + (None,) * (size - len(part))

    def get(self, path):
        """Node at `path`: a cell value for a full path, nested lists for a shorter one."""
        start, size = self.span(path)
        part = self.cells_at(start, size)
        return part[0] if size == 1 else self._build(part)

    def value_at(self, index: int):
        """The value of cell `index` (None for padding)."""
        if not 0 <= index < self.capacity():
            raise IndexError(f"index {index} out of range for capacity {self.capacity()}")
        if self._cells is None:                       # a character Unit: read its string
            return self._chars[index] if index < len(self._chars) else None
        return self._cells[index] if index < len(self._cells) else None

    def value(self, path):
        """The value of the cell at a full `path`."""
        return self.value_at(self.index_of(path))

    def values(self, padded: bool = True) -> list:
        """Every cell's value in order, with the padding (None) unless padded=False."""
        return list(self.padded() if padded else self.cells)

    def with_value_at(self, index: int, value) -> "Unit":
        """New Unit with cell `index` set to `value` (it may lie in the padding or beyond)."""
        if index < 0:
            raise IndexError(f"index {index} out of range: cells are counted from 0")
        value = _cells.check(value)
        cells = self.cells
        if index >= len(cells):
            cells = cells + (None,) * (index + 1 - len(cells))
        return Unit._make(cells[:index] + (value,) + cells[index + 1:])

    def with_values_at(self, changes: dict) -> "Unit":
        """New Unit with many cells set at once: {index: value}. One new Unit for all of them,
        where with_value_at would make one per cell."""
        if not changes:
            return self
        if min(changes) < 0:
            raise IndexError(f"index {min(changes)} out of range: cells are counted from 0")
        cells = list(self.cells)
        top = max(changes)
        if top >= len(cells):
            cells += [None] * (top + 1 - len(cells))
        for index, value in changes.items():
            cells[index] = _cells.check(value)
        return Unit._make(cells)

    def with_value(self, path, value) -> "Unit":
        """New Unit with the cell at full `path` set to `value`."""
        return self.with_value_at(self.index_of(path), value)

    replace = with_value

    # --- grouping -----------------------------------------------------------

    def blocks(self, level: int = 1) -> list:
        """The padded cells cut into the tuples held by each node `level` steps above the leaves.

        level=1 gives the five-cell leaf lists, level=2 groups of 25, and so on.
        """
        if not 1 <= level <= self._depth:
            raise ValueError(f"level must be 1-{self._depth}")
        size = BRANCH ** level
        p = self.padded()
        return [p[i:i + size] for i in range(0, len(p), size)]

    def pretty(self) -> str:
        """Multi-line view of the structure: one line per leaf list, indented by depth."""
        lines = []
        for i, block in enumerate(self.blocks(1)):
            path = self.path_of(i * BRANCH)[:-1]
            label = ".".join(map(str, path)) or "-"
            lines.append(f"{'  ' * len(path)}{label}: {list(block)!r}")
        return "\n".join(lines)

    def kinds(self) -> dict:
        """How many cells of each kind there are: word, int, bool, colour, unorm, empty."""
        from collections import Counter
        return dict(Counter(_cells.kind(c) for c in self.cells))

    # --- subtrees: split, merge, read and write whole branches --------------

    def subunit(self, path) -> "Unit":
        """The branch at `path` as its own Unit (trailing padding dropped)."""
        start, size = self.span(path)
        if self._cells is None:                       # a character Unit's branch is one too
            return Unit.from_chars(self._chars[start:start + size])
        return Unit._make(self._cells[start:start + size])

    def with_subunit(self, path, unit: "Unit") -> "Unit":
        """New Unit with the branch at `path` replaced by `unit`'s cells.

        `unit` must fit in the branch, which holds 5**(depth - len(path)) cells.
        """
        start, size = self.span(path)
        if len(unit) > size:
            raise ValueError(f"unit of {len(unit)} cells does not fit a branch of {size}")
        return Unit._make(self.cells_at(0, start) + unit.padded_to(size) + self.cells[start + size:])

    def padded_to(self, size: int) -> tuple:
        """The cells padded with None to `size` (at least len(self))."""
        if size < len(self.cells):
            raise ValueError(f"{len(self.cells)} cells do not fit {size}")
        return self.cells + (None,) * (size - len(self.cells))

    def split(self) -> list:
        """The five top-level branches as five Units. Inverse of `Unit.merge`."""
        return [self.subunit((i,)) for i in range(BRANCH)]

    @classmethod
    def merge(cls, units, depth: int | None = None) -> "Unit":
        """Join exactly five Units as the five branches of a new Unit of `depth`.

        Without `depth`, each branch is sized to fit the largest unit; pass the original
        depth to undo `split` exactly (e.g. `Unit.merge(u.split(), depth=u.depth())`).
        """
        units = list(units)
        if len(units) != BRANCH:
            raise ValueError(f"merge needs exactly {BRANCH} units, got {len(units)}")
        if depth is None:
            depth = 1 if all(len(u) <= 1 for u in units) else max(u.depth() for u in units) + 1
        size = BRANCH ** (depth - 1)
        if any(len(u) > size for u in units):
            raise ValueError(f"a unit does not fit a branch of {size} cells at depth {depth}")
        return cls._make(c for u in units for c in u.padded_to(size))

    # --- transforms: per-cell and pairwise ----------------------------------

    def map(self, fn, include_padding: bool = False) -> "Unit":
        """New Unit with `fn(value) -> value` applied to every cell (and the padding, if asked)."""
        source = self.padded() if include_padding else self.cells
        return Unit.from_values(fn(c) for c in source)

    def zip_with(self, other: "Unit", fn) -> "Unit":
        """New Unit from `fn(a, b) -> value` over both Units' cells, lined up at the larger depth."""
        depth = max(self._depth, other.depth())
        return Unit.from_values(fn(a, b) for a, b in zip(self.padded(depth), other.padded(depth)))

    def reduce(self, leaf, node=None):
        """Bottom-up computation over the tree.

        `leaf(cells)` gets each list of five cells and returns a value; `node(values)` gets
        the five values of each inner list and combines them (defaults to `leaf`). The value
        for the whole tree is returned.
        """
        node = node or leaf
        values = [leaf(list(block)) for block in self.blocks(1)]
        while len(values) > 1:
            values = [node(values[i:i + BRANCH]) for i in range(0, len(values), BRANCH)]
        return values[0]

    # --- comparison ---------------------------------------------------------

    def diff(self, other: "Unit") -> list:
        """Cells that differ, as (path, self_value, other_value), lined up at the larger depth."""
        depth = max(self._depth, other.depth())
        a, b = self.padded(depth), other.padded(depth)
        return [(self.path_at(i, depth), x, y) for i, (x, y) in enumerate(zip(a, b))
                if x is not y and not (x == y and type(x) is type(y))]      # _cells.same, inlined

    def patch(self, changes) -> "Unit":
        """Apply (path, _, new_value) changes as produced by `diff`."""
        if not changes:
            return self
        depth = max(self._depth, len(changes[0][0]))
        cells = list(self.padded(depth))
        for path, _, new in changes:
            if len(path) != depth:
                raise ValueError(f"all paths must have {depth} steps")
            cells[self.index_at(path)] = _cells.check(new)
        return Unit._make(cells)

    def distance(self, other: "Unit") -> int:
        """Number of differing cells (Hamming distance at the shared depth)."""
        return len(self.diff(other))

    def level_similarity(self, other: "Unit") -> list:
        """Fraction of identical nodes at each level, from the root (index 0) down to single cells.

        A node counts as identical when everything inside it matches, so this shows how
        coarse or fine the differences between two Units are.
        """
        depth = max(self._depth, other.depth())
        a, b = _cells.key(self.padded(depth)), _cells.key(other.padded(depth))
        result = []
        for level in range(depth + 1):
            size = BRANCH ** (depth - level)
            count = len(a) // size
            same = sum(a[i * size:(i + 1) * size] == b[i * size:(i + 1) * size] for i in range(count))
            result.append(same / count)
        return result

    def find(self, sub) -> list:
        """Paths where the cells of `sub` (text, a Unit or a list of values) start."""
        seq = (Unit(sub).cells if isinstance(sub, str) else
               sub.cells if isinstance(sub, Unit) else tuple(_cells.check(v) for v in sub))
        if not seq:
            return []
        mine, n = self.cells, len(seq)
        first, kind, key = seq[0], type(seq[0]), _cells.key(seq)
        # Only where the first cell matches is the rest compared.
        return [self.path_of(i) for i, c in enumerate(mine[:len(mine) - n + 1])
                if c == first and type(c) is kind and (n == 1 or _cells.key(mine[i:i + n]) == key)]

    def to_chars(self) -> str:
        """One character per cell (`unikoodi.cells.encode_v1`), for views that show cells as text.

        Works when every cell is a one-character word, an int 0-5, a bool, a unorm or empty.
        """
        if self._chars is not None:
            return self._chars
        return "".join(map(_cells.encode_v1, self.cells))

    # --- storage and messaging ----------------------------------------------

    def is_text(self) -> bool:
        """True when the cells are exactly the words of `text` (so the text alone stores them).
        Known at once for a Unit made from text; worked out once for any other."""
        if self._istext is None:
            yes = all(isinstance(c, str) for c in self.cells) and tokenize(self.text) == list(self.cells)
            object.__setattr__(self, "_istext", yes)
        return self._istext

    def to_dict(self) -> dict:
        """Plain JSON-safe dict that round-trips exactly."""
        if self.is_text():
            return {"text": self.text}
        return {"cells": [_cells.to_json(c) for c in self.cells]}

    @classmethod
    def from_dict(cls, data: dict) -> "Unit":
        if "cells" in data:
            return cls.from_values(_cells.from_json(c) for c in data["cells"])
        return cls(data["text"])

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_json(cls, s: str) -> "Unit":
        return cls.from_dict(json.loads(s))

    def to_bytes(self) -> bytes:
        """The cells as compact bytes (`unikoodi.cells.pack`)."""
        return _cells.pack(self.cells)

    @classmethod
    def from_bytes(cls, data: bytes) -> "Unit":
        return cls._make(_cells.unpack(data))

    def digest(self) -> str:
        """Stable SHA-256 fingerprint; unlike `hash`, it is the same across processes."""
        return hashlib.sha256(b"UNIT/2\n" + self.to_bytes()).hexdigest()

    def save(self, path, extra: dict | None = None) -> dict:
        """Write a .unit file (see UnitWriter); returns its header."""
        text = self.is_text()
        with UnitWriter(path, extra=extra, cells=not text) as w:
            w.write(self.text if text else self.cells)
        return w.header

    @classmethod
    def load(cls, path, verify: bool = True) -> "Unit":
        """Read a .unit file; with `verify`, check its length and SHA-256 against the header."""
        with open(path, "rb") as f:
            header = _read_header(f)
            data = f.read()
        if verify and hashlib.sha256(data).hexdigest() != header["sha256"]:
            raise ValueError(f"{path}: content does not match its checksum")
        if header.get("format", 1) == 1:  # one character per cell
            chars = data.decode("utf-8")
            if verify and len(chars) != header["length"]:  # counts trailing empties, which cells drop
                raise ValueError(f"{path}: {len(chars)} characters do not match the header's {header['length']}")
            return cls._make(map(_cells.decode_v1, chars))
        elif header.get("body") == "cells":
            unit = cls.from_bytes(data)
        else:
            unit = cls(data.decode("utf-8"))
        if verify and len(unit) != header["length"]:
            raise ValueError(f"{path}: {len(unit)} cells do not match the header's {header['length']}")
        return unit

    @classmethod
    def from_image(cls, source, side: int = 125, mode: str = "rgb64", background=(0, 0, 0),
                   dither: bool | None = None) -> "Unit":
        """A picture fitted into side x side pixels, one Colour cell each (lossy; see unikoodi.image)."""
        from .image import from_image
        return from_image(source, side, mode, background, dither)

    def to_image(self, scale: int = 1, background=(0, 0, 0)):
        """The picture a Unit made by Unit.from_image holds, as a PIL image."""
        from .image import to_image
        return to_image(self, scale, background)

    @classmethod
    def from_picture(cls, source) -> "Unit":
        """A picture at its full size, exactly: `to_picture` gives every pixel back (unikoodi.picture)."""
        from .picture import encode
        return encode(source)

    def to_picture(self):
        """The picture a Unit made by Unit.from_picture holds, pixel for pixel, as a PIL image."""
        from .picture import decode
        return decode(self)

    @staticmethod
    def peek(path) -> dict:
        """The header of a .unit file (length, depth, checksum, extra) without reading the cells."""
        with open(path, "rb") as f:
            return _read_header(f)

    @staticmethod
    def annotate(path, **extra) -> dict:
        """Merge `extra` into a .unit file's header in place; the cells are not touched.

        The header has a fixed size, so this is cheap for any Unit. Keys set to None are removed.
        """
        with open(path, "r+b") as f:
            header = _read_header(f)
            merged = {**header.get("extra", {}), **extra}
            header["extra"] = {k: v for k, v in merged.items() if v is not None}
            raw = _encode_header(header)
            f.seek(0)
            f.write(raw)
        return header

    # --- Python protocols ---------------------------------------------------

    def __len__(self) -> int:
        return len(self._chars) if self._chars is not None else len(self._cells)

    def __iter__(self):
        return iter(self._chars if self._cells is None else self._cells)

    def __getitem__(self, index):
        """A cell (None past the end) or, for a slice, a tuple of cells."""
        seq = self._chars if self._cells is None else self._cells   # a character Unit: its string
        if isinstance(index, slice):
            return tuple(seq[index])
        if index < 0:
            index += len(seq)
        return seq[index] if 0 <= index < len(seq) else None

    def __str__(self) -> str:
        return self.text

    def __eq__(self, other) -> bool:
        """Equal cells, kinds kept apart (cells 1, True and 1.0 differ)."""
        if not isinstance(other, Unit):
            return NotImplemented
        if self is other:
            return True
        if self._chars is not None and other._chars is not None:  # two character Units
            return self._chars == other._chars
        mine, theirs = self.cells, other.cells
        return mine == theirs and all(type(a) is type(b) for a, b in zip(mine, theirs))

    def __hash__(self) -> int:
        if self._key is None:                       # equal Units have equal cells: hash those
            object.__setattr__(self, "_key", hash(self.cells))
        return self._key

    def __add__(self, other) -> "Unit":
        """Concatenate the cells of another Unit, or of a str's words."""
        if isinstance(other, str):
            other = Unit(other)
        if not isinstance(other, Unit):
            return NotImplemented
        return Unit._make(self.cells + other.cells)

    def __reduce__(self):  # pickling (multiprocessing, torch.save) despite __slots__ + immutability
        return (Unit.from_bytes, (self.to_bytes(),))

    def __repr__(self) -> str:
        if len(self) <= 60 and self.is_text() and len(self.text) <= 60:
            return f"Unit({self.text!r})"
        shown = ", ".join(map(repr, self.cells[:8]))
        more = f", … {len(self.cells)} cells" if len(self.cells) > 8 else ""
        return f"Unit.from_values([{shown}{more}], depth {self._depth})"


# --- .unit files --------------------------------------------------------------
# A fixed-size header line, then the cells:
#   UNIT/2 {"format": 2, "length": cells, "depth": d, "body": "text"|"cells", "sha256": "...", "extra": {...}}␠…␤
# body "text": UTF-8 text whose words are the cells (streamable as plain text);
# body "cells": unikoodi.cells.pack bytes, for Units holding numbers, colours, gaps, ...
# Format 1 files ("UNIT/1 ", one character per cell) are still read.

UNIT_MAGIC = b"UNIT/2 "
MAGICS = (b"UNIT/1 ", b"UNIT/2 ")
HEADER_SIZE = 4096


def header_chars(header: dict) -> int:
    """Characters of text in a .unit file with a text body (format 1 counted characters as cells)."""
    return header.get("chars", header["length"]) if header.get("format", 1) == 2 else header["length"]


def _read_header(f) -> dict:
    raw = f.read(HEADER_SIZE)
    if len(raw) != HEADER_SIZE or raw[:7] not in MAGICS:
        raise ValueError("not a .unit file")
    header = json.loads(raw[7:].decode("utf-8"))
    header.setdefault("format", 1)
    return header


def _encode_header(header: dict) -> bytes:
    magic = MAGICS[0] if header.get("format", 1) == 1 else UNIT_MAGIC
    line = magic + json.dumps(header, ensure_ascii=False).encode("utf-8")
    if len(line) >= HEADER_SIZE:
        raise ValueError(f"header is {len(line)} bytes; it must stay under {HEADER_SIZE} (keep `extra` small)")
    return line.ljust(HEADER_SIZE - 1, b" ") + b"\n"


class UnitWriter:
    """Stream a Unit into a .unit file without holding it all in memory.

    Text (the default): `write(text)` appends text and returns the character offset where it
    starts; `last_cell` is the cell index where its first word landed.

        with UnitWriter("big.unit", extra={"source": "simplewiki"}) as w:
            for piece in pieces:
                offset = w.write(piece)

    Cells (`cells=True`): `write(values)` appends cells and returns the first one's index.
    """

    def __init__(self, path, extra: dict | None = None, cells: bool = False):
        self.path, self.extra, self.cells = str(path), extra or {}, cells
        self.tmp = self.path + ".tmp"
        self.length = 0          # characters written (text) or cells written (cells)
        self._counter = _cells.WordCounter()  # text: words so far
        self.last_cell = 0
        self._sha, self.header = hashlib.sha256(), None
        self._packer = _cells.Packer() if cells else None
        self._f = open(self.tmp, "wb")
        self._f.write(b" " * HEADER_SIZE)

    def _out(self, data: bytes):
        self._f.write(data)
        self._sha.update(data)

    def write(self, data) -> int:
        """Append text (or, with cells=True, an iterable of cell values)."""
        if self.cells:
            values = [_cells.check(v) for v in data]
            start = self.last_cell = self.length
            self._out(self._packer.feed(values))
            self.length += len(values)
            return start
        if not isinstance(data, str):
            raise TypeError("this writer takes text; open it with cells=True for other cells")
        start = self.length
        if not data:
            return start
        self.last_cell = self._counter.feed(data)
        self._out(data.encode("utf-8"))
        self.length += len(data)
        return start

    def cell_count(self) -> int:
        """Cells written so far (trailing empty cells are padding and not counted)."""
        if self.cells:
            return self.length - self._packer._empty
        return self._counter.count

    def close(self):
        count = self.cell_count()
        if self.cells:
            self._out(self._packer.close())
        self.header = {"format": 2, "length": count, "depth": Unit.depth_for(count),
                       "body": "cells" if self.cells else "text", "sha256": self._sha.hexdigest(),
                       "extra": self.extra}
        if not self.cells:
            self.header["chars"] = self.length
        self._f.seek(0)
        self._f.write(_encode_header(self.header))
        self._f.close()
        os.replace(self.tmp, self.path)

    def abort(self):
        self._f.close()
        os.remove(self.tmp)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_):
        self.abort() if exc_type else self.close()


__all__ = ["BRANCH", "HEADER_SIZE", "Colour", "Unit", "UnitWriter", "header_chars"]
