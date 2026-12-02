import hashlib
import json
import os

BRANCH = 5


class Unit:
    """Wraps a string and converts it to/from a 5-ary nested list structure.

    Every list in the structure has exactly five elements. Inner lists hold
    five sub-lists; leaf lists hold five single characters. A structure of
    depth d therefore holds 5**d characters, so the text is padded with
    `pad` up to the next power of five.

    Units are immutable: every operation returns a new Unit, so one Unit can be
    shared safely between models, threads and dict keys.
    """

    __slots__ = ("_text", "_pad", "_depth")

    def __init__(self, text: str, pad: str = " "):
        if not isinstance(text, str):
            raise TypeError("text must be a str")
        if not isinstance(pad, str) or len(pad) != 1:
            raise ValueError("pad must be a single character")
        object.__setattr__(self, "_text", text)
        object.__setattr__(self, "_pad", pad)
        object.__setattr__(self, "_depth", self.depth_for(len(text)))

    def __setattr__(self, name, value):
        raise AttributeError("Unit is immutable; operations return new Units")

    @property
    def text(self) -> str:
        return self._text

    @property
    def pad(self) -> str:
        return self._pad

    # --- addressing without a Unit ----------------------------------------
    # Paths are positions written in base 5, one digit per level, outermost first.

    @staticmethod
    def depth_for(length: int) -> int:
        """Smallest depth (at least 1) whose 5**depth cells hold `length` characters."""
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
        """Number of list levels needed to hold the text (at least 1)."""
        return self._depth

    def padded(self, depth: int | None = None) -> str:
        """The text padded with `pad` to exactly 5**depth characters.

        `depth` defaults to the smallest depth that fits; a larger one can be
        given to line this Unit up with a bigger one.
        """
        depth = self._check_depth(depth)
        return self._text.ljust(BRANCH ** depth, self._pad)

    def to_nested(self, depth: int | None = None) -> list:
        """Turn the text into nested lists of length five, characters at the leaves."""
        return self._build(self.padded(depth))

    def _check_depth(self, depth: int | None) -> int:
        if depth is None:
            return self._depth
        if depth < self._depth:
            raise ValueError(f"depth {depth} is too small; text needs {self._depth}")
        return depth

    @staticmethod
    def _build(chars: str) -> list:
        if len(chars) == BRANCH:
            return list(chars)
        size = len(chars) // BRANCH
        return [Unit._build(chars[i * size:(i + 1) * size]) for i in range(BRANCH)]

    @classmethod
    def from_nested(cls, nested: list, pad: str = " ", strip: bool = True) -> "Unit":
        """Rebuild a Unit from a nested structure; trailing padding is stripped by default."""
        text = "".join(cls._flatten(nested))
        if strip:
            text = text.rstrip(pad)
        return cls(text, pad)

    @staticmethod
    def _flatten(node) -> list:
        if not isinstance(node, list) or len(node) != BRANCH:
            raise ValueError("every list must have exactly five elements")
        if all(isinstance(c, str) for c in node):
            if any(len(c) != 1 for c in node):
                raise ValueError("leaf cells must be single characters")
            return list(node)
        out = []
        for child in node:
            out.extend(Unit._flatten(child))
        return out

    def _new(self, cells: str) -> "Unit":
        """New Unit from padded cells, dropping the trailing padding."""
        return Unit(cells.rstrip(self._pad), self._pad)

    # --- size -------------------------------------------------------------

    def capacity(self) -> int:
        """How many characters the structure holds at the current depth (5**depth)."""
        return BRANCH ** self._depth

    def free_space(self) -> int:
        """How many padding cells the structure has after the text."""
        return self.capacity() - len(self._text)

    # --- addressing ---------------------------------------------------------

    def path_of(self, index: int) -> tuple:
        """Path (one 0-4 index per level, outermost first) to the character at `index`.

        The path is just `index` written in base 5 with `depth` digits.
        """
        return self.path_at(index, self._depth)

    def index_of(self, path) -> int:
        """Inverse of path_of: flat character index for a path of 0-4 indices."""
        if len(path) != self._depth:
            raise ValueError(f"path must have {self._depth} steps, got {len(path)}")
        return self.index_at(path)

    def span(self, path) -> tuple:
        """(start, size) of the cells under `path`; an empty path is the whole structure."""
        if len(path) > self._depth:
            raise IndexError("path is longer than the structure is deep")
        size = BRANCH ** (self._depth - len(path))
        return self.index_at(path) * size, size

    def cells(self, start: int, size: int) -> str:
        """Padded cells start..start+size, without padding the whole text (cheap for huge Units)."""
        return self._text[start:start + size].ljust(size, self._pad)

    def get(self, path):
        """Node at `path`: a single character for a full path, a sub-list for a shorter one."""
        start, size = self.span(path)
        cells = self.cells(start, size)
        return cells if size == 1 else self._build(cells)

    def replace(self, path, char: str) -> "Unit":
        """New Unit with the character at full `path` swapped for `char`."""
        if len(char) != 1:
            raise ValueError("char must be a single character")
        i = self.index_of(path)
        p = self.padded()
        return self._new(p[:i] + char + p[i + 1:])

    # --- grouping -----------------------------------------------------------

    def blocks(self, level: int = 1) -> list:
        """Padded text cut into the strings held by each node `level` steps from the leaves.

        level=1 gives the five-character leaf groups, level=2 groups of 25, and so on.
        """
        if not 1 <= level <= self._depth:
            raise ValueError(f"level must be 1-{self._depth}")
        size = BRANCH ** level
        p = self.padded()
        return [p[i:i + size] for i in range(0, len(p), size)]

    def pretty(self) -> str:
        """Multi-line view of the structure: one line per leaf group, indented by depth."""
        lines = []
        for i, block in enumerate(self.blocks(1)):
            path = self.path_of(i * BRANCH)[:-1]
            label = ".".join(map(str, path)) or "-"
            lines.append(f"{'  ' * len(path)}{label}: {block!r}")
        return "\n".join(lines)

    # --- subtrees: split, merge, read and write whole branches --------------

    def subunit(self, path) -> "Unit":
        """The branch at `path` as its own Unit (trailing padding stripped)."""
        start, size = self.span(path)
        return self._new(self._text[start:start + size])

    def with_subunit(self, path, unit: "Unit") -> "Unit":
        """New Unit with the branch at `path` replaced by `unit`'s contents.

        `unit` must fit in the branch, which holds 5**(depth - len(path)) cells.
        """
        start, size = self.span(path)
        if len(unit) > size:
            raise ValueError(f"unit of length {len(unit)} does not fit a branch of {size}")
        head = self._text[:start].ljust(start, self._pad)
        return self._new(head + unit.text.ljust(size, self._pad) + self._text[start + size:])

    def split(self) -> list:
        """The five top-level branches as five Units. Inverse of `Unit.merge`."""
        return [self.subunit((i,)) for i in range(BRANCH)]

    @classmethod
    def merge(cls, units, pad: str = " ", depth: int | None = None) -> "Unit":
        """Join exactly five Units as the five branches of a new Unit of `depth`.

        Without `depth`, each branch is sized to fit the largest unit; pass the
        original depth to undo `split` exactly (e.g. `Unit.merge(u.split(), depth=u.depth())`).
        """
        units = list(units)
        if len(units) != BRANCH:
            raise ValueError(f"merge needs exactly {BRANCH} units, got {len(units)}")
        if depth is None:
            if all(len(u) <= 1 for u in units):
                depth = 1
            else:
                depth = max(u.depth() for u in units) + 1
        size = BRANCH ** (depth - 1)
        if any(len(u) > size for u in units):
            raise ValueError(f"a unit does not fit a branch of {size} cells at depth {depth}")
        text = "".join(u.text.ljust(size, pad) for u in units)
        return cls(text.rstrip(pad), pad)

    # --- transforms: per-cell and pairwise ----------------------------------

    def map(self, fn, include_padding: bool = False) -> "Unit":
        """New Unit with `fn(char) -> char` applied to every cell."""
        source = self.padded() if include_padding else self._text
        out = []
        for c in source:
            r = fn(c)
            if not isinstance(r, str) or len(r) != 1:
                raise ValueError(f"map function must return one character, got {r!r}")
            out.append(r)
        joined = "".join(out)
        return self._new(joined) if include_padding else Unit(joined, self._pad)

    def zip_with(self, other: "Unit", fn) -> "Unit":
        """New Unit from `fn(a, b) -> char` over both Units' cells, lined up at the larger depth."""
        depth = max(self._depth, other.depth())
        a, b = self.padded(depth), other.padded(depth)
        out = "".join(fn(x, y) for x, y in zip(a, b))
        if len(out) != len(a):
            raise ValueError("zip_with function must return one character per cell")
        return self._new(out)

    def reduce(self, leaf, node=None):
        """Bottom-up computation over the tree.

        `leaf(chars)` gets each list of five characters and returns a value;
        `node(values)` gets the five values of each inner list and combines them
        (defaults to `leaf`, for when values and characters are handled alike).
        The value for the whole tree is returned.
        """
        node = node or leaf
        values = [leaf(list(block)) for block in self.blocks(1)]
        while len(values) > 1:
            values = [node(values[i:i + BRANCH]) for i in range(0, len(values), BRANCH)]
        return values[0]

    # --- comparison ---------------------------------------------------------

    def diff(self, other: "Unit") -> list:
        """Cells that differ, as (path, self_char, other_char), lined up at the larger depth."""
        depth = max(self._depth, other.depth())
        a, b = self.padded(depth), other.padded(depth)
        return [(self.path_at(i, depth), x, y) for i, (x, y) in enumerate(zip(a, b)) if x != y]

    def patch(self, changes) -> "Unit":
        """Apply (path, _, new_char) changes as produced by `diff`."""
        if not changes:
            return self
        depth = max(self._depth, len(changes[0][0]))
        cells = list(self.padded(depth))
        for path, _, new in changes:
            if len(path) != depth:
                raise ValueError(f"all paths must have {depth} steps")
            cells[self.index_at(path)] = new
        return self._new("".join(cells))

    def distance(self, other: "Unit") -> int:
        """Number of differing cells (Hamming distance at the shared depth)."""
        return len(self.diff(other))

    def level_similarity(self, other: "Unit") -> list:
        """Fraction of identical nodes at each level, from the root (index 0) down to single cells.

        A node counts as identical when everything inside it matches, so this shows
        how coarse or fine the differences between two Units are.
        """
        depth = max(self._depth, other.depth())
        a, b = self.padded(depth), other.padded(depth)
        result = []
        for level in range(depth + 1):
            size = BRANCH ** (depth - level)
            count = len(a) // size
            same = sum(a[i * size:(i + 1) * size] == b[i * size:(i + 1) * size] for i in range(count))
            result.append(same / count)
        return result

    def find(self, sub: str) -> list:
        """Paths of every position where `sub` starts in the text."""
        paths, i = [], self._text.find(sub)
        while i != -1 and sub:
            paths.append(self.path_of(i))
            i = self._text.find(sub, i + 1)
        return paths

    # --- typed cells: int 0-5, bool, unorm, None (see unikoodi.cells) ---------

    @classmethod
    def from_values(cls, values, pad: str = " ") -> "Unit":
        """A Unit whose cells hold `values`: ints 0-5, bools, floats 0.0-1.0, None, or characters."""
        from .cells import encode_all
        return cls(encode_all(values), pad)

    def values(self, padded: bool = True) -> list:
        """Every cell's value in order; padding cells (past the text) read as None."""
        from .cells import decode
        out = [decode(c) for c in self._text]
        return out + [None] * (self.capacity() - len(out)) if padded else out

    def value_at(self, index: int):
        """The value of cell `index` (None for padding)."""
        from .cells import decode
        if not 0 <= index < self.capacity():
            raise IndexError(f"index {index} out of range for capacity {self.capacity()}")
        return decode(self._text[index]) if index < len(self._text) else None

    def value(self, path):
        """The value of the cell at a full `path`."""
        return self.value_at(self.index_of(path))

    def with_value(self, path, value) -> "Unit":
        """New Unit with the cell at full `path` set to `value` (any cell type)."""
        from .cells import encode
        return self.replace(path, encode(value))

    def nested_values(self) -> list:
        """Like to_nested(), with each cell's value in place of its character."""
        return self._build(self.values())

    def map_values(self, fn) -> "Unit":
        """New Unit with `fn(value) -> value` applied to every cell of the text."""
        from .cells import decode, encode_all
        return Unit(encode_all(fn(decode(c)) for c in self._text), self._pad)

    def kinds(self) -> dict:
        """How many cells of each kind the text holds: char, int, bool, unorm, empty."""
        from collections import Counter

        from .cells import kind
        return dict(Counter(kind(c) for c in self._text))

    # --- numeric view -------------------------------------------------------

    def to_codes(self, depth: int | None = None) -> list:
        """Same nested shape as `to_nested`, with Unicode code points in place of characters."""
        def conv(n):
            return [ord(c) if isinstance(c, str) else conv(c) for c in n]
        return conv(self.to_nested(depth))

    @classmethod
    def from_codes(cls, codes: list, pad: str = " ", strip: bool = True) -> "Unit":
        """Inverse of `to_codes`."""
        def conv(n):
            if not isinstance(n, list):
                raise ValueError("codes must be nested lists of integers")
            return [chr(c) if isinstance(c, int) else conv(c) for c in n]
        return cls.from_nested(conv(codes), pad, strip)

    # --- storage and messaging ----------------------------------------------

    def to_dict(self) -> dict:
        """Plain dict that round-trips exactly, including trailing pad characters."""
        return {"text": self._text, "pad": self._pad}

    @classmethod
    def from_dict(cls, data: dict) -> "Unit":
        return cls(data["text"], data.get("pad", " "))

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_json(cls, s: str) -> "Unit":
        return cls.from_dict(json.loads(s))

    def digest(self) -> str:
        """Stable SHA-256 fingerprint; unlike `hash`, it is the same across processes."""
        return hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()

    def save(self, path) -> dict:
        """Write a .unit file (see UnitWriter); returns its header."""
        with UnitWriter(path, self._pad) as w:
            w.write(self._text)
        return w.header

    @classmethod
    def load(cls, path, verify: bool = True) -> "Unit":
        """Read a .unit file; with `verify`, check its length and SHA-256 against the header."""
        with open(path, "rb") as f:
            header = _read_header(f)
            data = f.read()
        if verify and hashlib.sha256(data).hexdigest() != header["sha256"]:
            raise ValueError(f"{path}: content does not match its checksum")
        unit = cls(data.decode("utf-8"), header["pad"])
        if verify and len(unit) != header["length"]:
            raise ValueError(f"{path}: length {len(unit)} does not match header {header['length']}")
        return unit

    @classmethod
    def from_image(cls, source, side: int = 125, mode: str = "rgb64", background=(0, 0, 0),
                   dither: bool | None = None) -> "Unit":
        """A picture (path, file or PIL image; PNG, JPEG, GIF, BMP, WebP, ...) as a Unit.

        The picture is fitted into side x side pixels (side = 5, 25, 125, 625 or 3125), one
        character per pixel, with row and column digits interleaved in each path so every two
        levels split the picture into a 5 x 5 grid. mode: "rgb64" (ASCII, 64 colours, dithered
        from 125 px), "rgb4096" or "gray256". See unit_image.py. Needs Pillow.
        """
        from .image import image_to_text
        return cls(image_to_text(source, side, mode, background, dither))

    def to_image(self, scale: int = 1, background=(0, 0, 0)):
        """The picture this Unit holds (made by Unit.from_image) as a PIL image."""
        from .image import to_image
        return to_image(self, scale, background)

    @staticmethod
    def peek(path) -> dict:
        """The header of a .unit file (length, depth, pad, checksum, extra) without reading the text."""
        with open(path, "rb") as f:
            return _read_header(f)

    @staticmethod
    def annotate(path, **extra) -> dict:
        """Merge `extra` into a .unit file's header in place; the text is not touched.

        The header has a fixed size, so this is cheap for any Unit. Keys set to None are removed.
        """
        with open(path, "r+b") as f:
            header = _read_header(f)
            merged = {**header.get("extra", {}), **extra}
            header["extra"] = {k: v for k, v in merged.items() if v is not None}
            f.seek(0)
            f.write(_encode_header(header))
        return header

    # --- Python protocols ---------------------------------------------------

    def __len__(self) -> int:
        return len(self._text)

    def __iter__(self):
        return iter(self._text)

    def __str__(self) -> str:
        return self._text

    def __eq__(self, other) -> bool:
        if not isinstance(other, Unit):
            return NotImplemented
        return self._text == other.text and self._pad == other.pad

    def __hash__(self) -> int:
        return hash((self._text, self._pad))

    def __add__(self, other) -> "Unit":
        """Concatenate with another Unit or a str; keeps this Unit's pad."""
        if isinstance(other, Unit):
            other = other.text
        if not isinstance(other, str):
            return NotImplemented
        return Unit(self._text + other, self._pad)

    def __reduce__(self):  # pickling (multiprocessing, torch.save) despite __slots__ + immutability
        return (Unit, (self._text, self._pad))

    def __repr__(self) -> str:
        if len(self._text) > 60:
            return f"Unit({self._text[:40]!r}… {len(self._text)} chars, depth {self._depth})"
        return f"Unit({self._text!r})"


# --- .unit files --------------------------------------------------------------
# A fixed-size header line, then the text as UTF-8:
#   UNIT/1 {"length": ..., "depth": ..., "pad": " ", "sha256": "...", "extra": {...}}<spaces>\n
# The header has a fixed size so a writer can stream text of unknown length and fill
# the header in at the end; readers can peek at it without loading the text.

UNIT_MAGIC = b"UNIT/1 "
HEADER_SIZE = 4096


def _read_header(f) -> dict:
    raw = f.read(HEADER_SIZE)
    if not raw.startswith(UNIT_MAGIC) or len(raw) != HEADER_SIZE:
        raise ValueError("not a .unit file")
    return json.loads(raw[len(UNIT_MAGIC):].decode("utf-8"))


def _encode_header(header: dict) -> bytes:
    line = UNIT_MAGIC + json.dumps(header, ensure_ascii=False).encode("utf-8")
    if len(line) >= HEADER_SIZE:
        raise ValueError(f"header is {len(line)} bytes; it must stay under {HEADER_SIZE} (keep `extra` small)")
    return line.ljust(HEADER_SIZE - 1, b" ") + b"\n"


class UnitWriter:
    """Stream text into a .unit file without holding it all in memory.

        with UnitWriter("big.unit", extra={"source": "simplewiki"}) as w:
            for piece in pieces:
                offset = w.write(piece)   # character offset where the piece starts
    """

    def __init__(self, path, pad: str = " ", extra: dict | None = None):
        if len(pad) != 1:
            raise ValueError("pad must be a single character")
        self.path, self.pad, self.extra = str(path), pad, extra or {}
        self.tmp = self.path + ".tmp"
        self.length, self._sha, self.header = 0, hashlib.sha256(), None
        self._f = open(self.tmp, "wb")
        self._f.write(b" " * HEADER_SIZE)

    def write(self, text: str) -> int:
        """Append text; returns the character offset it starts at."""
        start = self.length
        data = text.encode("utf-8")
        self._f.write(data)
        self._sha.update(data)
        self.length += len(text)
        return start

    def close(self):
        self.header = {"length": self.length, "depth": Unit.depth_for(self.length), "pad": self.pad,
                       "sha256": self._sha.hexdigest(), "extra": self.extra}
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
