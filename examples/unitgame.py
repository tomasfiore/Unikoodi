"""Shared pieces of the Unit arcade games (unit_rally.py, unit_breaker.py, unit_arcade.py).

Everything a game knows lives in Units:

* **field**: a depth-10 Unit of 5**10 = 9 765 625 one-character cells, 3125 x 3125, addressed like a
  picture Unit: row and column digits interleaved, (y1, x1, y2, x2, ..., y5, x5). It is drawn
  anew every frame. The game itself measures the field in 25 x 25 *game units*; one game
  unit is a 125 x 125 square of cells, which is one branch four levels down.
* **state**: a Unit of typed cells, read and written through a `Layout` of named fields. A
  position is five int cells, the base-5 digits of a cell coordinate, so a pair of positions
  is exactly one full path into the field; velocities are unorm cells mapped to -s..s;
  counters are several base-5 digit cells.
* **glyphs**: the big digits are 5 x 5 Units of boolean cells, one leaf list per row.

A cell's index in the field Unit is a part from its row plus a part from its column
(``Y_PART[y] + X_PART[x]``), so a `Canvas` writes rectangles and discs straight into Unit
order, and a whole branch (a block, say) is one contiguous slice. Reading the field back
at fewer levels (`field_view`) is a stride over the Unit's text: dropping its last levels.
"""
from __future__ import annotations

import base64
import os
import sys
import time
from pathlib import Path

try:
    import curses
except ImportError:              # in a browser (pygbag) there is no terminal: the arcade draws with pygame
    curses = None

import numpy as np

from unikoodi import Unit

SIDE = 25                       # the field measures 25 x 25 game units...
LEVELS = 5                      # ...drawn at 5**5 = 3125 cells a side: a depth-10 field Unit
FINE = 5 ** LEVELS
SCALE = FINE // SIDE            # 125 cells per game unit
CELLS = FINE * FINE             # 9 765 625
WIDTH = SIDE * 2 + 2            # on a terminal: a game unit is two characters wide, plus the border
HEIGHT = SIDE + 2
PANEL = WIDTH + 2               # x where the side panel starts
MIN_W, MIN_H = PANEL + 28, HEIGHT + 1


# ---------------------------------------------------------------------------
# State Units
# ---------------------------------------------------------------------------

class Layout:
    """Named fields stored in the typed cells of a state Unit.

    Field kinds:
        "int"          one int cell, 0-5
        "bool"         one bool cell
        "unorm"        one unorm cell, 0.0-1.0 in 256 steps
        "pos"          a coordinate in game units, 0.0-24.99, to the cell (1/125): five int
                       cells holding the base-5 digits of the cell coordinate 0-3124
        ("signed", s)  one unorm cell holding -s..s
        ("count", n)   a counter of n base-5 digit cells, 0 .. 5**n - 1
        ("fixed", n, step, low)
                       a number low .. low + (5**n - 1) * step, to the step: n base-5 digit
                       cells counting steps from low (positions in metres, angles, speeds)
    """

    WIDTHS = {"int": 1, "bool": 1, "unorm": 1, "pos": LEVELS, "signed": 1}

    def __init__(self, **fields):
        self.fields = {}
        at = 0
        for name, kind in fields.items():
            if isinstance(kind, tuple) and kind[0] == "fixed":
                kind, arg = "fixed", kind[1:]                     # (digits, step, low)
            else:
                kind, arg = kind if isinstance(kind, tuple) else (kind, None)
            self.fields[name] = (at, kind, arg)
            at += arg if kind == "count" else arg[0] if kind == "fixed" else self.WIDTHS[kind]
        self.size = at
        self._memo: dict = {}                             # id -> (Unit, its fields), see read

    def new(self, **values) -> Unit:
        blank = {"int": [0], "bool": [False], "unorm": [0.0], "pos": [0] * LEVELS, "signed": [0.5]}
        cells = []
        for _, kind, arg in self.fields.values():
            cells += [0] * arg if kind == "count" else [0] * arg[0] if kind == "fixed" else blank[kind]
        zero = {name: 0.0 for name, (_, kind, arg) in self.fields.items()   # fixed fields start at 0
                if kind == "fixed" and arg[2] < 0 <= arg[2] + (5 ** arg[0] - 1) * arg[1]}
        return self.set(Unit.from_values(cells), **{**zero, **values})

    def get(self, state: Unit, name: str):
        at, kind, arg = self.fields[name]
        v = state.value_at
        if kind in ("int", "bool", "unorm"):
            return v(at)
        if kind == "signed":
            return (v(at) * 2 - 1) * arg
        n = 0
        for i in range(LEVELS if kind == "pos" else arg[0] if kind == "fixed" else arg):
            n = n * 5 + v(at + i)
        if kind == "fixed":
            return arg[2] + n * arg[1]
        return n / SCALE if kind == "pos" else n

    def set(self, state: Unit, **values) -> Unit:
        changes = {}
        for name, value in values.items():
            at, kind, arg = self.fields[name]
            if kind == "bool":
                cells = [bool(value)]
            elif kind == "int":
                cells = [max(0, min(5, int(value)))]
            elif kind == "unorm":
                cells = [max(0.0, min(1.0, float(value)))]
            elif kind == "signed":
                cells = [max(0.0, min(1.0, (value / arg + 1) / 2))]
            else:
                if kind == "pos":
                    n, width = max(0, min(FINE - 1, round(value * SCALE))), LEVELS
                elif kind == "fixed":
                    digits, step, low = arg
                    n, width = max(0, min(5 ** digits - 1, round((value - low) / step))), digits
                else:
                    n, width = max(0, min(5 ** arg - 1, int(value))), arg
                cells = []
                for _ in range(width):
                    n, digit = divmod(n, 5)
                    cells.insert(0, digit)
            for i, cell in enumerate(cells):
                changes[at + i] = cell
        return state.with_values_at(changes)

    def read(self, state: Unit) -> dict:
        """All fields as a dict (a fresh one: change it freely). Units never change, so the last
        few Units read are remembered and read again for free."""
        hit = self._memo.get(id(state))
        if hit is None or hit[0] is not state:
            if len(self._memo) > 256:
                self._memo.clear()
            hit = self._memo[id(state)] = (state, {name: self.get(state, name) for name in self.fields})
        return dict(hit[1])


# ---------------------------------------------------------------------------
# Field Units
# ---------------------------------------------------------------------------

def _parts():
    """Y_PART[y] + X_PART[x] is the field-Unit index of cell (x, y): digits interleaved."""
    v = np.arange(FINE, dtype=np.int64)
    y_part, x_part = np.zeros(FINE, np.int64), np.zeros(FINE, np.int64)
    for k in range(LEVELS):                          # digit k of a coordinate, most significant first
        digit = (v // 5 ** (LEVELS - 1 - k)) % 5
        y_part += digit * 5 ** (2 * LEVELS - 1 - 2 * k)
        x_part += digit * 5 ** (2 * LEVELS - 2 - 2 * k)
    return y_part, x_part


Y_PART, X_PART = _parts()


def cell_path(x: int, y: int) -> tuple:
    """The path of game unit (x, y): a depth-4 branch of the field, 125 x 125 cells."""
    return (y // 5, x // 5, y % 5, x % 5)


def branch_span(path) -> tuple:
    """(start, size) of the cells under a path prefix: a contiguous slice of the field Unit."""
    start = sum(d * 5 ** (2 * LEVELS - 1 - i) for i, d in enumerate(path))
    return start, 5 ** (2 * LEVELS - len(path))


def branch_template(prefix: int, image: np.ndarray) -> np.ndarray:
    """A row-major picture of one branch (prefix digits fixed) in the branch's own Unit order.

    A prefix of p digits fixes ceil(p/2) row digits and floor(p/2) column digits, so the
    branch is 5**(LEVELS - ceil(p/2)) cells high and 5**(LEVELS - p//2) wide.
    """
    high, wide = 5 ** (LEVELS - (prefix + 1) // 2), 5 ** (LEVELS - prefix // 2)
    assert image.shape == (high, wide), (image.shape, (high, wide))
    out = np.empty(high * wide, np.uint8)
    out[Y_PART[:high, None] + X_PART[None, :wide]] = image
    return out


class Canvas:
    """Draws one frame of the field straight into Unit order; `unit()` makes the field Unit."""

    def __init__(self, background: np.ndarray | None = None):
        self.cells = background.copy() if background is not None else np.full(CELLS, ord(" "), np.uint8)

    @staticmethod
    def _span(a: float, b: float) -> tuple:
        return max(0, round(a * SCALE)), min(FINE, round(b * SCALE))

    def rect(self, x0: float, y0: float, x1: float, y1: float, char: str):
        """Fill [x0, x1) x [y0, y1), in game units."""
        (xa, xb), (ya, yb) = self._span(x0, x1), self._span(y0, y1)
        if xa < xb and ya < yb:
            self.cells[Y_PART[ya:yb, None] + X_PART[None, xa:xb]] = ord(char)

    def disc(self, cx: float, cy: float, r: float, char: str, ry: float | None = None):
        """A disc (an ellipse `ry` high, if given)."""
        ry = r if ry is None else ry
        (xa, xb), (ya, yb) = self._span(cx - r, cx + r), self._span(cy - ry, cy + ry)
        if xa >= xb or ya >= yb:
            return
        ys, xs = np.arange(ya, yb), np.arange(xa, xb)
        inside = (((ys[:, None] + 0.5) / SCALE - cy) / ry) ** 2 + (((xs[None, :] + 0.5) / SCALE - cx) / r) ** 2 <= 1
        self.cells[(Y_PART[ys][:, None] + X_PART[xs][None, :])[inside]] = ord(char)

    def branch(self, path, template):
        """Fill the branch under a path prefix with a template (or one character)."""
        start, size = branch_span(path)
        self.cells[start:start + size] = ord(template) if isinstance(template, str) else template

    def unit(self) -> Unit:
        # One cell per character: blank cells are " " words, so the field stays 5**10 cells (depth 10).
        return Unit.from_chars(self.cells.tobytes().decode("ascii"))


def field_view(field: Unit, levels: int = 4) -> np.ndarray:
    """The field read `levels` levels deep per axis: a (5**levels)-square row-major array of
    character codes, taking every 5**(LEVELS - levels)th cell along each axis. In the Unit that
    is a stride over its text: its last 2 * (LEVELS - levels) levels are dropped.
    """
    step = 25 ** (LEVELS - levels)
    cells = np.frombuffer(field.text[::step].encode("ascii"), np.uint8)
    axes = (*range(0, 2 * levels, 2), *range(1, 2 * levels, 2))
    return cells.reshape((5,) * (2 * levels)).transpose(axes).reshape(5 ** levels, 5 ** levels)


def field_cells(field: Unit, x0: int, y0: int, size: int) -> np.ndarray:
    """A size x size square of cells at full resolution, from cell (x0, y0)."""
    cells = np.frombuffer(field.text.encode("ascii"), np.uint8)
    ys = np.clip(np.arange(y0, y0 + size), 0, FINE - 1)
    xs = np.clip(np.arange(x0, x0 + size), 0, FINE - 1)
    return cells[Y_PART[ys][:, None] + X_PART[xs][None, :]]


def field_rows(field: Unit, priority: str = " ", minimum: dict | None = None, points: str = "") -> list:
    """The field as 25 x 25 characters, one per game unit, from 25 x 25 samples of each.

    priority: characters from least to most important; a unit shows the most important one
              among its samples (unlisted characters rank just above a space).
    minimum:  {char: share}: a char counts in a unit only if it covers at least that share
              of it (so a paddle overlapping a neighbour by a sliver does not spill into it).
    points:   chars shown only in the one unit they cover most (a ball between two units).
    """
    view = field_view(field, 4)                     # 625 x 625
    samples = view.reshape(SIDE, 25, SIDE, 25).transpose(0, 2, 1, 3).reshape(SIDE, SIDE, 625)
    blank = np.uint8(ord(" "))
    for ch, share in (minimum or {}).items():
        is_ch = samples == ord(ch)
        thin = is_ch.sum(-1) < share * 625
        samples = np.where(is_ch & thin[..., None], blank, samples)
    for ch in points:
        is_ch = samples == ord(ch)
        counts = is_ch.sum(-1)
        if counts.any():
            best = np.zeros_like(counts, dtype=bool)
            best.flat[counts.argmax()] = True
            samples = np.where(is_ch & ~best[..., None], blank, samples)
    rank = np.ones(256, np.int32)
    for i, ch in enumerate(priority):
        rank[ord(ch)] = i + (0 if ch == " " else 2)
    key = (rank[samples] << 8 | samples).max(axis=-1)
    return ["".join(chr(k & 255) for k in row) for row in key]


# ---------------------------------------------------------------------------
# Records: best scores kept between games in a .unit file
# ---------------------------------------------------------------------------

RECORDS = Layout(
    breaker_score=("count", 6), breaker_level="int",
    rally_best=("count", 2), rally_wins=("count", 3), rally_beaten="int",
    chess_wins=("count", 3), chess_beaten="int", morphy_beaten="bool",
    racer_best=("count", 7), racer_wins=("count", 3),
    hopper_best=("count", 7),
    kart_best0=("count", 7), kart_best1=("count", 7), kart_best2=("count", 7), kart_wins=("count", 3),
)
RECORDS_PATH = Path(os.environ.get("UNIKOODI_ARCADE")
                    or Path.home() / ".local" / "share" / "unikoodi" / "arcade.unit")


WEB = sys.platform == "emscripten"    # running in a browser, built with pygbag
STORAGE_KEY = "unikoodi-arcade"        # in a browser the records Unit lives in localStorage


def _storage():
    import platform  # pygbag's: the page's window object
    return platform.window.localStorage


def load_records() -> Unit:
    """The records Unit from disk (in a browser: from localStorage, as the .unit file's bytes
    in base64), or a fresh one (missing or damaged). Fields are only ever added at the end, so
    an older, shorter records Unit keeps its values."""
    try:
        if WEB:
            saved = _storage().getItem(STORAGE_KEY)
            if not saved:
                return RECORDS.new()
            RECORDS_PATH.parent.mkdir(parents=True, exist_ok=True)
            RECORDS_PATH.write_bytes(base64.b64decode(str(saved)))
        records = Unit.load(RECORDS_PATH)
    except Exception:                  # missing, damaged, or storage blocked by the browser
        return RECORDS.new()
    if len(records) == RECORDS.size:
        return records
    if len(records) < RECORDS.size:
        return Unit.from_values(records.cells + RECORDS.new().cells[len(records):])
    return RECORDS.new()


def save_records(records: Unit) -> None:
    try:
        RECORDS_PATH.parent.mkdir(parents=True, exist_ok=True)
        records.save(RECORDS_PATH)
        if WEB:
            _storage().setItem(STORAGE_KEY, base64.b64encode(RECORDS_PATH.read_bytes()).decode("ascii"))
    except Exception:
        pass  # records are a nicety; a read-only home or blocked storage must not stop the game


FONTS = Path(__file__).resolve().parent / "fonts"   # bundled fonts (the web build has no system fonts)
FONT_FILES = {"dejavusansmono": "DejaVuSansMono.ttf", "dejavusans": "DejaVuSans.ttf"}


def font_file(*names):
    """A font file for the first of `names` found: bundled in fonts/, else a system font (via
    pygame), else None (pygame's default font)."""
    for name in names:
        bundled = FONTS / FONT_FILES.get(name, name)
        if bundled.is_file():
            return str(bundled)
    if WEB:
        return None
    import pygame
    for name in names:
        found = pygame.font.match_font(name)
        if found:
            return found
    return None


# ---------------------------------------------------------------------------
# Showing Units
# ---------------------------------------------------------------------------

def compact(value) -> str:
    if value is None:
        return "·"
    if isinstance(value, bool):
        return "T" if value else "F"
    if isinstance(value, float):
        return f".{round(value * 99):02d}"
    return str(value)


def unit_lines(unit: Unit, used: int, title: str) -> list:
    """A Unit's leaf lists as text, one per line, up to the last used cell."""
    values = unit.values()
    lines = [title]
    for at in range(0, used, 5):
        path = "".join(str(d) for d in unit.path_of(at)[:-1])
        lines.append(f" {path} [" + " ".join(compact(v) for v in values[at:at + 5]) + "]")
    return lines


# ---------------------------------------------------------------------------
# Glyph Units: 5 x 5 boolean cells, one leaf list per row
# ---------------------------------------------------------------------------

_DIGIT_ROWS = {  # 4 columns each; a blank fifth column is added below
    "0": ("####", "#..#", "#..#", "#..#", "####"),
    "1": ("..#.", ".##.", "..#.", "..#.", ".###"),
    "2": ("####", "...#", "####", "#...", "####"),
    "3": ("####", "...#", ".###", "...#", "####"),
    "4": ("#..#", "#..#", "####", "...#", "...#"),
    "5": ("####", "#...", "####", "...#", "####"),
    "6": ("####", "#...", "####", "#..#", "####"),
    "7": ("####", "...#", "..#.", ".#..", ".#.."),
    "8": ("####", "#..#", "####", "#..#", "####"),
    "9": ("####", "#..#", "####", "...#", "####"),
    ":": ("....", ".#..", "....", ".#..", "...."),
    "-": ("....", "....", "####", "....", "...."),
}
GLYPHS = {ch: Unit.from_values([c == "#" for row in rows for c in row + "."])
          for ch, rows in _DIGIT_ROWS.items()}  # 25 bool cells: a depth-2 Unit


# ---------------------------------------------------------------------------
# The screen
# ---------------------------------------------------------------------------

COLOURS = ("white", "red", "green", "yellow", "blue", "magenta", "cyan")


class Screen:
    def __init__(self, win):
        self.win = win
        self.pairs, self.extra, self.board_at = {}, {}, None
        if curses.has_colors():
            curses.start_color()
            try:
                curses.use_default_colors()
                background = -1
            except curses.error:
                background = curses.COLOR_BLACK
            for i, name in enumerate(COLOURS, 1):
                curses.init_pair(i, getattr(curses, f"COLOR_{name.upper()}"), background)
                self.pairs[name] = curses.color_pair(i)

    def put(self, y: int, x: int, text: str, colour: str | None = None, bold: bool = False, dim: bool = False):
        height, width = self.win.getmaxyx()
        if not (0 <= y < height and 0 <= x < width - 1):
            return
        attr = self.pairs.get(colour, 0) | (curses.A_BOLD if bold else 0) | (curses.A_DIM if dim else 0)
        try:
            self.win.addstr(y, x, text[:width - 1 - x], attr)
        except curses.error:
            pass

    def centre(self, y: int, text: str, colour=None, bold=False):
        """Centred over the field."""
        self.put(y, max(0, (WIDTH - len(text)) // 2), text, colour, bold)

    def field(self, field: Unit, style, floor: bool = True, top: int = 0, border: str = "blue",
              colours=None, terminal=None):
        """Draw a field Unit as 25 x 25 game units; style(char, x, y) -> (two characters, colour,
        bold); `terminal` holds field_rows' options. `colours` (char -> (colour, bold, dim)) is for
        the graphical window, which draws the cells themselves."""
        self.put(top, 0, "┌" + "─" * (SIDE * 2) + "┐", border, border != "blue")
        for y, row in enumerate(field_rows(field, **(terminal or {}))):
            self.put(top + 1 + y, 0, "│", border, border != "blue")
            for x, char in enumerate(row):
                if char != " ":
                    text, colour, bold = style(char, x, y)
                    self.put(top + 1 + y, 1 + 2 * x, text, colour, bold)
            self.put(top + 1 + y, WIDTH - 1, "│", border, border != "blue")
        self.put(top + SIDE + 1, 0, ("└" + "─" * (SIDE * 2) + "┘") if floor
                 else ("└" + "╌" * (SIDE * 2) + "┘"), border if floor or border != "blue" else "red")

    # --- a chess board ---------------------------------------------------------------
    GLYPH = {"K": "♚", "Q": "♛", "R": "♜", "B": "♝", "N": "♞", "P": "♟"}

    def _pair(self, fg: int, bg: int) -> int:
        key = (fg, bg)
        if key not in self.extra:
            number = 20 + len(self.extra)
            if number >= curses.COLOR_PAIRS:
                return 0
            curses.init_pair(number, fg, bg)
            self.extra[key] = curses.color_pair(number)
        return self.extra[key]

    def board(self, top: int, left: int, board: str, marks: dict, flipped: bool = False):
        """An 8 x 8 board of 6 x 3 character squares; board is 64 characters a1..h8.
        marks: {square: "last" | "check" | "selected" | "target" | "capture"}, "cursor": square."""
        rich = curses.has_colors() and curses.COLORS >= 256
        colours = ({"light": 180, "dark": 137, "last": 186, "check": 167, "selected": 108, "target": 151,
                    "capture": 174, "white": 231, "black": 16} if rich else
                   {"light": curses.COLOR_YELLOW, "dark": curses.COLOR_GREEN, "last": curses.COLOR_CYAN,
                    "check": curses.COLOR_RED, "selected": curses.COLOR_BLUE, "target": curses.COLOR_CYAN,
                    "capture": curses.COLOR_MAGENTA, "white": curses.COLOR_WHITE, "black": curses.COLOR_BLACK})
        self.board_at = (top, left, flipped)
        cursor = marks.get("cursor")
        hint_to, hint_from = {}, {}
        for frm, to, n in marks.get("hints", []):                   # recommended moves, numbered
            hint_to.setdefault(to, n)
            hint_from.setdefault(frm, n)
        for row in range(8):
            rank = row if flipped else 7 - row
            self.put(top + 1 + row * 3, left, str(rank + 1), "blue")
            for col in range(8):
                f = 7 - col if flipped else col
                s = rank * 8 + f
                shade = marks.get(s) or ("light" if (rank + f) % 2 else "dark")
                piece = board[s]
                fg = colours["white" if piece.isupper() else "black"]
                attr = self._pair(fg, colours[shade]) | (curses.A_BOLD if piece.isupper() else 0)
                y, x = top + row * 3, left + 2 + col * 6
                middle = f"  {self.GLYPH[piece.upper()]}   " if piece != "." else \
                    ("  ••  " if shade == "target" else "      ")
                lines = ["      ", middle, "      "]
                if s == cursor:
                    lines = ["┌    ┐", middle, "└    ┘"]
                if s in hint_to:                                    # "→1": where recommendation 1 goes
                    lines[0] = lines[0][:1] + f"→{hint_to[s]}" + lines[0][3:]
                if s in hint_from:
                    lines[2] = lines[2][:4] + f"{hint_from[s]}" + lines[2][5:]
                for i, text in enumerate(lines):
                    try:
                        self.win.addstr(y + i, x, text, attr)
                    except curses.error:
                        pass
        for col in range(8):
            f = 7 - col if flipped else col
            self.put(top + 24, left + 2 + col * 6 + 2, "abcdefgh"[f], "blue")

    def click(self, x: int, y: int):
        """The key code for a mouse click at a character cell: CLICK + square, or None."""
        if not self.board_at:
            return None
        top, left, flipped = self.board_at
        col, row = (x - left - 2) // 6, (y - top) // 3
        if not (0 <= col < 8 and 0 <= row < 8 and x >= left + 2):
            return None
        rank, f = (row, 7 - col) if flipped else (7 - row, col)
        return 1000 + rank * 8 + f

    def dialog(self, top: int, title: str, items: list, colour: str = "yellow", width: int = 32):
        """A framed box over the field: a centred bold title, then left-aligned items."""
        left = (WIDTH - width - 2) // 2
        rows = [("", False), (title, True), ("", False)] + [(text, False) for text in items] + [("", False)]
        self.put(top, left, "╭" + "─" * width + "╮", colour)
        for i, (text, bold) in enumerate(rows, 1):
            self.put(top + i, left, "│", colour)
            self.put(top + i, left + 1, text.center(width) if bold else ("    " + text).ljust(width),
                     colour if bold else None, bold)
            self.put(top + i, left + 1 + width, "│", colour)
        self.put(top + len(rows) + 1, left, "╰" + "─" * width + "╯", colour)

    def big(self, y: int, x: int, text: str, colour=None):
        """Big characters drawn from their glyph Units."""
        for k, ch in enumerate(text):
            glyph = GLYPHS.get(ch)
            if glyph is None:
                continue
            for r, row in enumerate(glyph.to_nested()):
                self.put(y + r, x + 6 * k, "".join("█" if on else " " for on in row), colour, True)


def read_keys(win) -> set:
    keys = set()
    key = win.getch()
    while key != -1:
        keys.add(key)
        key = win.getch()
    return keys


def pressed(keys: set, *names) -> bool:
    """True if any of the keys (characters, case-insensitive, or curses key codes) was pressed."""
    for name in names:
        if isinstance(name, str):
            if ord(name.lower()) in keys or ord(name.upper()) in keys:
                return True
        elif name in keys:
            return True
    return False


def run(game, tick, draw, fps: float = 30):
    """Run tick(game, keys) -> game (None quits) and draw(screen, game) at `fps` in curses."""
    os.environ.setdefault("ESCDELAY", "25")

    def main(win):
        curses.curs_set(0)
        win.nodelay(True)
        win.keypad(True)
        curses.mousemask(curses.BUTTON1_CLICKED | curses.BUTTON1_PRESSED)
        screen = Screen(win)
        current = game
        while True:
            start = time.monotonic()
            keys = read_keys(win)
            if curses.KEY_MOUSE in keys:                 # a click on a board becomes a key code
                try:
                    _, mx, my, _, _ = curses.getmouse()
                    code = screen.click(mx, my)
                    if code is not None:
                        keys.add(code)
                except curses.error:
                    pass
            current = tick(current, keys)
            if current is None:
                return
            win.erase()
            height, width = win.getmaxyx()
            if height < MIN_H or width < MIN_W:
                screen.put(0, 0, f"Make the terminal at least {MIN_W} x {MIN_H} (now {width} x {height}).")
                screen.put(1, 0, "Q quits.")
            else:
                draw(screen, current)
            win.refresh()
            time.sleep(max(0.0, 1 / fps - (time.monotonic() - start)))

    curses.wrapper(main)
