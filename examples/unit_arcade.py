"""Unit Arcade: a graphical window for Unit Rally, Breaker, Chess, Racer, Hopper and Kart.

Rally, Breaker, Chess and Hopper are unchanged: their rules and their draw functions are the ones
the terminal versions use. This module only swaps the curses screen for a pygame one (``PygameScreen``)
with the same drawing calls, which paints the field Unit's cells instead of a 25 x 25
summary, and it reads held keys directly, so two players can hold their keys at once.

    pip install pygame-ce                      # or: pip install pygame
    python examples/unit_arcade.py             # choose a game
    python examples/unit_arcade.py rally       # or start one directly
    python examples/unit_arcade.py breaker
    python examples/unit_arcade.py racer       # its own 625 x 625 monitor Unit, drawn 1:1
    python examples/unit_arcade.py hopper      # a moose by a Finnish lake: hop spruces, duck loons
    python examples/unit_arcade.py kart        # a 3D kart race on an ASCII (or unipixel) screen

Every frame is a depth-10 field Unit of 3125 x 3125 cells. The window is sized to the screen
(`--cell` pixels per game unit; 25 gives the old 625 x 625 field) and draws the field from all
of its cells, each screen pixel showing the cell under it, so on a large screen the field is
shown at close to its full resolution; Z turns on a lens that shows the cells under the mouse
at 1:1. Faint lines mark the field's 5 x 5 top-level branches.

Every game has sound (synthesized in unitsound.py; F8 mutes), and gamepads steer like the arrow
keys (unitpad.py). F2 turns every game, and the chooser, into a screen of unipixels (unitpixel.py):
each cell a colour and an opacity, drawn like an LED panel over the last frame. In Unit Breaker
the mouse steers the slate (to the cell), the wheel nudges it one cell, and a click launches the
ball.
"""
from __future__ import annotations

import argparse
import asyncio
import re
import sys
import traceback

import numpy as np
import pygame
import unit_breaker
import unit_chess
import unit_hopper
import unit_kart
import unit_racer
import unit_rally
from unitgame import (
    FINE,
    GLYPHS,
    RECORDS,
    SIDE,
    WEB,
    WIDTH,
    X_PART,
    Y_PART,
    field_cells,
    font_file,
    load_records,
)
from unitpad import Gamepads
from unitpixel import BLUE, DIM_TEXT, GREEN, SCREEN, SHADOW, TEXT, YELLOW, Pixels
from unitsound import Audio
from unittouch import BACK, PAUSE, Button, Touch, dpad, from_touch, top

COLS, ROWS = 80, 28                       # the terminal grid the games lay themselves out on
LENS = 250                                # the zoom lens: cells shown at full resolution
BACKGROUND, FIELD = (9, 12, 22), (14, 19, 34)
GRID = (24, 32, 54)
PALETTE = {None: (200, 208, 226), "white": (236, 240, 250), "red": (238, 84, 84), "green": (92, 214, 124),
           "yellow": (250, 206, 72), "blue": (86, 112, 196), "magenta": (214, 104, 226), "cyan": (72, 204, 228)}
HELD = {pygame.K_w: ord("w"), pygame.K_s: ord("s"), pygame.K_a: ord("a"), pygame.K_d: ord("d"),
        pygame.K_UP: 259, pygame.K_DOWN: 258, pygame.K_LEFT: 260, pygame.K_RIGHT: 261}
SPECIAL = {pygame.K_UP: 259, pygame.K_DOWN: 258, pygame.K_LEFT: 260, pygame.K_RIGHT: 261,
           pygame.K_RETURN: 10, pygame.K_KP_ENTER: 10, pygame.K_ESCAPE: 27,
           pygame.K_KP_PLUS: ord("+"), pygame.K_KP_MINUS: ord("-")}
GAMES = {  # module, new game, two lines for the chooser, whether held keys repeat every frame
    "rally": (unit_rally, lambda: (unit_rally.new_match(0, 3, screen=unit_rally.TITLE), load_records()),
              "two paddles, first to 5", "you vs the computer, or 2 players", True),
    "breaker": (unit_breaker, lambda: unit_breaker.new_game(load_records(), True, screen=unit_breaker.TITLE),
                "a slate and a wall of blocks", "five levels, up to five lives", True),
    "chess": (unit_chess, lambda: unit_chess.new_game(load_records()),
              "every position a 125-cell Unit", "5 levels, Morphy, masters", False),
    # The racer runs its own loop in this window (unit_racer.play): no start, tick or draw.
    "racer": (unit_racer, None, "a 625 × 625 monitor Unit", "a race of road, not laps", True),
    "hopper": (unit_hopper, lambda: unit_hopper.new_game(load_records(), True, screen=unit_hopper.TITLE),
               "a moose by a Finnish lake", "hop spruces, duck loons", True),
    # Unit Kart, like the racer, runs its own loop (unit_kart.play).
    "kart": (unit_kart, None, "a 3D kart race in ASCII or unipixels", "drifts, items", True),
}
ACCENTS = ("cyan", "magenta", "yellow", "green", "red", "blue")
CARD, CARD_TOP = 2.7, 6.3                 # chooser: rows per game card, row of the first
PIXELS_ACROSS = 200                       # unipixels across a frame the games draw themselves


def shade(rgb, bold=False, dim=False, alpha=None):
    r, g, b = rgb
    if bold:
        r, g, b = (min(255, int(c * 1.12 + 12)) for c in (r, g, b))
    if dim:
        r, g, b = (int(c * 0.55) for c in (r, g, b))
    return (r, g, b) if alpha is None else (r, g, b, alpha)


class PygameScreen:
    """The drawing calls of unitgame.Screen, on a pygame surface."""

    def __init__(self, surface, cw: int, ch: int, font_path: str | None):
        self.surface, self.cw, self.ch = surface, cw, ch
        self.font = pygame.font.Font(font_path, int(ch * 0.78))
        self.bold = pygame.font.Font(font_path, int(ch * 0.78))
        self.bold.set_bold(True)
        self.cache = {}
        self.zoom, self.grid, self.last, self.sample, self.stride = False, None, None, None, None
        self.board_at, self.piece_font, self.label_font = None, None, None
        self.targets = []                                 # (rect, key code) of tappable dialog lines

    # --- text -------------------------------------------------------------
    def _text(self, text, colour, bold, dim):
        key = (text, colour, bold, dim)
        if key not in self.cache:
            font = self.bold if bold else self.font
            self.cache[key] = font.render(text, True, shade(PALETTE.get(colour, PALETTE[None]), bold, dim))
            if len(self.cache) > 4000:
                self.cache.clear()
        return self.cache[key]

    def put(self, y, x, text, colour=None, bold=False, dim=False):
        if text.strip():
            at = (int(x * self.cw), int(y * self.ch + self.ch * 0.08))
            self.surface.blit(self._text(text, colour, bold, dim), at)

    def centre(self, y, text, colour=None, bold=False):
        surf = self._text(text, colour, bold, False)
        self.surface.blit(surf, ((WIDTH * self.cw - surf.get_width()) // 2, y * self.ch))

    # --- the field ----------------------------------------------------------
    def field(self, field, style, floor=True, top=0, border="blue", colours=None, terminal=None):
        """Draw the field Unit's cells through a colour table, as an 8-bit picture whose
        palette is that table (the cells' character codes are its pixels), plus a lens at
        full resolution while Z is on."""
        side = SIDE * self.ch                                    # 625 pixels at --cell 25
        area = pygame.Rect(self.cw, (top + 1) * self.ch, side, side)
        lut = np.empty((256, 3), np.uint8)
        lut[:] = FIELD
        for char, (name, bold, dim) in (colours or {}).items():
            lut[ord(char)] = shade(PALETTE[name], bold, dim)
        lut[0] = GRID                                            # code 0: the branch lines
        codes = self._view(field, side)                          # (x, y): side x side codes
        codes[(codes == ord(" ")) & self._grid(codes.shape[0])] = 0   # the Unit's 5 x 5 branches
        picture = pygame.surfarray.make_surface(codes)
        picture.set_palette([tuple(c) for c in lut])
        if picture.get_width() != side:
            picture = pygame.transform.scale(picture, (side, side))
        self.surface.blit(picture, area.topleft)
        edge = shade(PALETTE[border], border != "blue")
        width = 2 if border == "blue" else 4
        pygame.draw.rect(self.surface, edge, area.inflate(6, 6), width, border_radius=6)
        if not floor:                                            # an open floor: a dashed red line
            pygame.draw.line(self.surface, BACKGROUND, (area.left - 3, area.bottom + 2),
                             (area.right + 2, area.bottom + 2), width + 1)
            for k in range(0, area.width, 12):
                pygame.draw.line(self.surface, PALETTE["red"] if border == "blue" else edge,
                                 (area.left + k, area.bottom + 2), (area.left + k + 6, area.bottom + 2), width)
        self.last = (field, area, lut)                           # for the lens, drawn over everything

    def _view(self, field, side: int) -> np.ndarray:
        """The field as side x side character codes, indexed (x, y). Up to 625 pixels: the Unit one level up
        (every fifth cell). Larger: every pixel reads the cell under its centre, from all
        3125 x 3125 cells."""
        if side <= 625:                                          # every fifth cell each way
            if self.stride is None:                              # (x, y) -> index in text[::25]
                at = np.arange(625) * 5
                self.stride = (X_PART[at][:, None] + Y_PART[at][None, :]) // 25
            return np.frombuffer(field.text[::25].encode("ascii"), np.uint8)[self.stride]
        if self.sample is None or self.sample.shape[0] != side:   # indexed (x, y), as pygame wants
            at = ((np.arange(side) + 0.5) * FINE / side).astype(np.int64)
            self.sample = X_PART[at][:, None] + Y_PART[at][None, :]
        return np.frombuffer(field.text.encode("ascii"), np.uint8)[self.sample]

    def to_units(self, px: int) -> float | None:
        """A window x coordinate over the last field drawn, in game units (None off the field)."""
        if not self.last:
            return None
        area = self.last[1]
        return (px - area.left) / area.width * SIDE if area.left <= px < area.right else None

    def _grid(self, n: int) -> np.ndarray:
        if self.grid is None or self.grid.shape[0] != n:
            lines = np.zeros(n, bool)
            lines[:: n // 5] = True
            self.grid = lines[:, None] | lines[None, :]
        return self.grid

    def lens(self):
        """LENS x LENS cells around the mouse at full resolution: one cell per pixel."""
        if not (self.zoom and self.last):
            return
        field, area, lut = self.last
        mx, my = pygame.mouse.get_pos()
        if not area.collidepoint(mx, my):
            return
        scale = FINE / area.width                                # cells per screen pixel
        cx, cy = int((mx - area.left) * scale), int((my - area.top) * scale)
        cells = field_cells(field, cx - LENS // 2, cy - LENS // 2, LENS)
        picture = pygame.surfarray.make_surface(lut[cells].swapaxes(0, 1))
        box = picture.get_rect(center=(mx, my)).clamp(area)
        self.surface.blit(picture, box.topleft)
        pygame.draw.rect(self.surface, PALETTE["yellow"], box.inflate(4, 4), 2, border_radius=4)
        label = self._text(f"cells {cx - LENS // 2}..{cx + LENS // 2}, 1:1", "yellow", False, False)
        self.surface.blit(label, (box.left, box.bottom + 4))

    # --- a chess board -------------------------------------------------------------
    LIGHT, DARK = (238, 216, 178), (176, 132, 96)
    MARKS = {"last": (226, 206, 96), "selected": (120, 180, 110), "check": (220, 80, 70)}
    GLYPH = {"K": "♚", "Q": "♛", "R": "♜", "B": "♝", "N": "♞", "P": "♟"}

    def board(self, top, left, board, marks, flipped=False):
        """An 8 x 8 board in the space the terminal gives it (48 x 24 characters)."""
        side = min(48 * self.cw, 24 * self.ch) // 8 * 8
        x0, y0 = (left + 2) * self.cw, top * self.ch + 4
        square = side // 8
        self.board_at = (x0, y0, square, flipped)
        if self.piece_font is None or self.piece_font.get_height() < square * 0.9:
            path = font_file("dejavusans", "freesans")
            self.piece_font = pygame.font.Font(path, int(square * 0.82))
            self.label_font = pygame.font.Font(path, max(10, square // 6))
        cursor = marks.get("cursor")
        for row in range(8):
            for col in range(8):
                rank, f = (row, 7 - col) if flipped else (7 - row, col)
                s = rank * 8 + f
                r = pygame.Rect(x0 + col * square, y0 + row * square, square, square)
                light = (rank + f) % 2 == 1
                pygame.draw.rect(self.surface, self.LIGHT if light else self.DARK, r)
                mark = marks.get(s)
                if mark in self.MARKS:
                    layer = pygame.Surface(r.size, pygame.SRCALPHA)
                    layer.fill((*self.MARKS[mark], 150 if mark != "check" else 190))
                    self.surface.blit(layer, r.topleft)
                if col == 0 or row == 7:                         # coordinates in the corners
                    ink = self.DARK if light else self.LIGHT
                    if col == 0:
                        self.surface.blit(self.label_font.render(str(rank + 1), True, ink), (r.left + 3, r.top + 2))
                    if row == 7:
                        text = self.label_font.render("abcdefgh"[f], True, ink)
                        self.surface.blit(text, (r.right - text.get_width() - 3, r.bottom - text.get_height() - 1))
                piece = board[s]
                if piece != ".":
                    self._piece(piece, r)
                if mark == "target":
                    pygame.draw.circle(self.surface, (60, 90, 60), r.center, square * 0.14)
                elif mark == "capture":
                    pygame.draw.circle(self.surface, (60, 90, 60), r.center, square * 0.46, max(3, square // 14))
                if s == cursor:
                    pygame.draw.rect(self.surface, PALETTE["blue"], r.inflate(-2, -2), 4, border_radius=4)
        pygame.draw.rect(self.surface, (60, 44, 30), (x0 - 3, y0 - 3, side + 6, side + 6), 3, border_radius=4)
        if marks.get("hints"):
            self._arrows(marks["hints"], x0, y0, square, flipped)

    ARROWS = {1: (40, 170, 90), 2: (50, 120, 210), 3: (150, 150, 150)}

    def _arrows(self, hints, x0, y0, square, flipped):
        """Recommended moves as numbered arrows, the best on top."""
        import math
        layer = pygame.Surface(self.surface.get_size(), pygame.SRCALPHA)

        def centre(s):
            rank, f = s // 8, s % 8
            col, row = (7 - f, rank) if flipped else (f, 7 - rank)
            return x0 + col * square + square / 2, y0 + row * square + square / 2

        for frm, to, n in sorted(hints, key=lambda h: -h[2]):
            (ax, ay), (bx, by) = centre(frm), centre(to)
            angle = math.atan2(by - ay, bx - ax)
            head = square * 0.34
            tip = (bx - math.cos(angle) * square * 0.18, by - math.sin(angle) * square * 0.18)
            base = (tip[0] - math.cos(angle) * head, tip[1] - math.sin(angle) * head)
            colour = (*self.ARROWS[n], 170)
            pygame.draw.line(layer, colour, (ax, ay), base, max(4, square // 7))
            wing = head * 0.6
            left = (base[0] + math.sin(angle) * wing, base[1] - math.cos(angle) * wing)
            right = (base[0] - math.sin(angle) * wing, base[1] + math.cos(angle) * wing)
            pygame.draw.polygon(layer, colour, [tip, left, right])
            pygame.draw.circle(layer, (*self.ARROWS[n], 235), (int(ax), int(ay)), square // 6)
            label = self.label_font.render(str(n), True, (255, 255, 255))
            layer.blit(label, label.get_rect(center=(int(ax), int(ay))))
        self.surface.blit(layer, (0, 0))

    def _piece(self, piece: str, r: pygame.Rect):
        glyph = self.GLYPH[piece.upper()]
        white = piece.isupper()
        body = (250, 248, 240) if white else (28, 26, 30)
        edge = (30, 28, 32) if white else (230, 228, 220)
        outline = self.piece_font.render(glyph, True, edge)
        rect = outline.get_rect(center=(r.centerx, r.centery + r.height * 0.03))
        for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2), (-1, -1), (1, 1), (-1, 1), (1, -1)):
            self.surface.blit(outline, rect.move(dx, dy))
        self.surface.blit(self.piece_font.render(glyph, True, body), rect)

    def tap(self, pos):
        """The key of the dialog line under a tap or a click, if any."""
        for rect, code in self.targets:
            if rect.collidepoint(pos):
                return code
        return None

    def click_px(self, pos):
        if not self.board_at:
            return None
        x0, y0, square, flipped = self.board_at
        col, row = (pos[0] - x0) // square, (pos[1] - y0) // square
        if not (0 <= col < 8 and 0 <= row < 8):
            return None
        rank, f = (row, 7 - col) if flipped else (7 - row, col)
        return 1000 + rank * 8 + f

    # --- big digits and dialogs --------------------------------------------------
    def big(self, y, x, text, colour=None):
        rgb = shade(PALETTE.get(colour, PALETTE[None]), True)
        for k, char in enumerate(text):
            glyph = GLYPHS.get(char)
            if glyph is None:
                continue
            for r, row in enumerate(glyph.to_nested()):      # a glyph is a Unit of bool cells
                for c, on in enumerate(row):
                    if on:
                        px = pygame.Rect((x + 6 * k + c) * self.cw, (y + r) * self.ch, self.cw, self.ch)
                        pygame.draw.rect(self.surface, rgb, px.inflate(-2, -3), border_radius=2)

    def dialog(self, top, title, items, colour="yellow", width=32):
        """A box of lines; every line that starts with a key ("1  play White", "space  play",
        "Q queen   R rook") can be tapped or clicked to press that key."""
        rows = [("", False), (title, True), ("", False)] + [(t, False) for t in items] + [("", False)]
        left = (WIDTH - width - 2) // 2
        for i, text in enumerate(items):
            keys = dialog_keys(text)
            for start, end, code in keys:
                x0 = (left + 5 + start) * self.cw
                x1 = (left + 5 + end) * self.cw
                if len(keys) == 1:                         # one key: the whole line is the target
                    x0, x1 = (left + 2) * self.cw, (left + width) * self.cw
                self.targets.append((pygame.Rect(x0 - self.cw, (top + 4 + i) * self.ch - self.ch // 4,
                                                 x1 - x0 + 2 * self.cw, self.ch * 3 // 2), code))
        box = pygame.Rect(left * self.cw, top * self.ch, (width + 2) * self.cw, (len(rows) + 2) * self.ch)
        layer = pygame.Surface(box.size, pygame.SRCALPHA)
        layer.fill((8, 11, 20, 225))
        self.surface.blit(layer, box.topleft)
        pygame.draw.rect(self.surface, PALETTE.get(colour), box, 2, border_radius=10)
        for i, (text, bold) in enumerate(rows, 1):
            if bold:
                surf = self._text(text, colour, True, False)
                self.surface.blit(surf, (box.centerx - surf.get_width() // 2, (top + i) * self.ch + self.ch * 0.08))
            else:
                self.put(top + i, left + 1, "    " + text)


def card_record(name: str, records) -> str:
    """The player's best in a game, for its card in the chooser ("" before any)."""
    get = lambda field: RECORDS.get(records, field)  # noqa: E731
    if name == "rally" and (get("rally_wins") or get("rally_best")):
        return f"{get('rally_wins')} wins · rally {get('rally_best')}"
    if name == "breaker" and get("breaker_score"):
        return f"record {get('breaker_score')}"
    if name == "chess" and get("chess_wins"):
        return f"{get('chess_wins')} wins" + (" · beat Morphy" if get("morphy_beaten") else "")
    if name == "racer" and get("racer_best"):
        return f"best {unit_racer.clock_text(get('racer_best'))}"
    if name == "hopper" and get("hopper_best"):
        return f"record {get('hopper_best')}"
    if name == "kart":
        times = [get(f"kart_best{i}") for i in range(len(unit_kart.TRACKS))]
        if any(times):
            return f"best {unit_kart.clock_text(min(t for t in times if t))}"
    return ""


KEY_WORDS = {"space": 32, "enter": 10, "esc": 27, "←": 260, "→": 261, "↑": 259, "↓": 258}


def dialog_keys(text: str) -> list:
    """(start, end, key code) for each key a dialog line offers: its parts (split at three or
    more spaces) that start with a key ("1", "Q", "space", "←"), the part's span shared out if it
    starts with several ("← →")."""
    out = []
    for m in re.finditer(r"\S(?:.*?\S)?(?=\s{3,}|$)", text):
        words = m.group().split()
        keys = []
        for word in words:
            code = KEY_WORDS.get(word.lower())
            if code is None and len(word) == 1 and word.isalnum():
                code = ord(word.lower())
            if code is None:
                break
            keys.append(code)
        if not keys or len(keys) == len(words) and len(words) > 1 and not all(len(w) == 1 for w in words):
            continue
        span = (m.end() - m.start()) / len(keys)
        for i, code in enumerate(keys):
            out.append((int(m.start() + i * span), int(m.start() + (i + 1) * span), code))
    return out


def font_and_cell(target_ch: int = 24):
    path = font_file("dejavusansmono", "monospace")
    return path, max(8, target_ch // 2), target_ch


def fit_cell() -> int:
    """The largest game unit (in pixels, even) whose window fits on the screen: the window is
    COLS half-units wide and ROWS units high, and leaves room for the title bar and a panel."""
    sizes = pygame.display.get_desktop_sizes() if hasattr(pygame.display, "get_desktop_sizes") else []
    width, height = sizes[0] if sizes else (1280, 800)
    return max(16, min(int(width * 0.96) // (COLS // 2), int(height * 0.88) // ROWS) // 2 * 2)


def key_codes(event) -> int | None:
    if event.key in SPECIAL:
        return SPECIAL[event.key]
    if event.unicode and len(event.unicode) == 1 and ord(event.unicode) < 128:
        return ord(event.unicode.lower()) if event.unicode.isalpha() else ord(event.unicode)
    return None


PAD_KEYS = {"up": 259, "down": 258, "left": 260, "right": 261}   # a pad's directions as arrow keys
UNITS = ("U", "K_u", "u")
PIX = ("PIX", "K_F2", "")                 # the unipixel screen, on or off
TOUCH = {   # on-screen buttons per game (the racer and the kart lay out their own)
    "rally": dpad(Button("a", "a", "GO", held=False, key="K_SPACE", char=" "), vertical_only=True)
    + top(BACK, PAUSE, UNITS, PIX),
    "breaker": dpad(Button("a", "a", "LAUNCH", held=False, key="K_SPACE", char=" "), horizontal_only=True)
    + top(BACK, PAUSE, UNITS, PIX),
    "chess": top(BACK, ("FLIP", "K_f", "f"), ("UNDO", "K_t", "t"), UNITS, PIX),
    "hopper": [Button("a", "a", "JUMP"), Button("b", "b", "DUCK")] + top(BACK, PAUSE, UNITS, PIX),
}
TOUCH_HELD = {"up": 259, "down": 258, "left": 260, "right": 261, "a": 32, "b": 258}
PAD_BUTTONS = {"a": {ord(" "), 10}, "start": {ord("p")}, "back": {27}}


async def play(window, scr, clock, name: str, fps: int, frames: int | None = None, script=None,
               audio: Audio | None = None, pads: Gamepads | None = None, touch: Touch | None = None) -> bool:
    """Run one game until its menu quits (True) or the window closes (False). Each frame the
    game's `sounds` (before, after) are played through `audio`; `pads` steer like the arrows;
    `touch` puts buttons on the screen and turns taps into clicks."""
    module, start, _, _, held = GAMES[name]
    if start is None:                                      # a game with a loop of its own
        return await module.play(pygame, window, frames=frames, autopilot=bool(script), audio=audio, pads=pads,
                                 touch=touch)
    if touch:
        touch.layout(TOUCH.get(name, []))
    game, frame = start(), 0
    mouse = hasattr(module, "pointer")                      # a game the mouse steers (Breaker)
    hold_space = getattr(module, "HOLD_SPACE", False)       # a held space matters (Hopper's jump)
    sounds = getattr(module, "sounds", None)
    was = set()                                            # pad directions held last frame

    def native():
        """Unipixels drawn by the game itself: then the ordinary draw is not shown, and is only
        done when a tap needs its dialog lines (it is most of a frame's time in a browser)."""
        return SCREEN.on and hasattr(module, "pixels")

    def click(pos):
        if native():                                       # the ordinary draw was skipped: lay out
            board_at = scr.board_at                        # its tappable dialog lines for this tap,
            scr.targets = []                               # keeping the board where unipixels put it
            module.draw(scr, game)
            scr.board_at = board_at
        code = scr.tap(pos)
        if code is None:
            code = scr.click_px(pos)                       # a board square
        if code is not None:
            keys.add(code)
        elif mouse and scr.to_units(pos[0]) is not None:
            keys.add(ord(" "))                             # a click launches the ball

    while frames is None or frame < frames:
        keys = {module.EXACT} if held and hasattr(module, "EXACT") else set()
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEMOTION, pygame.MOUSEWHEEL) and from_touch(event):
                continue                                   # a touch: handled as one below
            for action, value in touch.event(event) if touch else ():
                if action == "tap":
                    click(value)
                elif action == "drag" and mouse:
                    x = scr.to_units(value[0])
                    if x is not None:
                        keys.add(("pointer", x))
            button = pads.event(event) if pads else None
            if button:
                keys |= PAD_BUTTONS[button]
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_z:
                    scr.zoom = not scr.zoom
                    continue
                if event.key == pygame.K_F8 and audio:
                    audio.toggle()
                    continue
                if event.key == pygame.K_F2:
                    SCREEN.toggle()
                    continue
                code = key_codes(event)
                if code is not None:
                    keys.add(code)
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                click(event.pos)
            if mouse and event.type == pygame.MOUSEMOTION:
                x = scr.to_units(event.pos[0])
                if x is not None:
                    keys.add(("pointer", x))
            if mouse and event.type == pygame.MOUSEWHEEL:
                keys.add(("nudge", event.y - event.x))         # one cell per notch
        directions = pads.held() if pads else set()
        if held:
            pressed = pygame.key.get_pressed()
            keys |= {code for key, code in HELD.items() if pressed[key]}   # held keys move every frame
            keys |= {PAD_KEYS[d] for d in directions}
            if hold_space and (pressed[pygame.K_SPACE] or (pads and pads.button_held())):
                keys.add(ord(" "))
            if touch:
                keys |= {TOUCH_HELD[n] for n in touch.held() if n in TOUCH_HELD}
        else:
            keys |= {PAD_KEYS[d] for d in directions - was}               # a pad tap: one key
        was = directions
        if script:
            keys |= script.get(frame, set())
        before, game = game, module.tick(game, keys)
        if game is None:
            return True
        if audio and sounds:
            audio.play(*sounds(before, game))
        if native():                                       # unipixels drawn by the game itself
            fr = Pixels(*SCREEN.native(*window.get_size(), across=PIXELS_ACROSS)[:2], BACKGROUND)
            module.pixels(fr, game)
            window.fill((0, 0, 0))
            p, ox, oy = SCREEN.show(pygame, window, fr)
            if getattr(fr, "board", None):                 # clicks land on the board drawn there
                bx, by, square, flipped = fr.board
                scr.board_at = (ox + bx * p, oy + by * p, square * p, flipped)
        else:
            window.fill(BACKGROUND)
            scr.targets = []
            module.draw(scr, game)                         # (also where dialogs can be tapped)
            scr.lens()
            SCREEN.present(pygame, window, BACKGROUND)      # unipixels, if they are on (F2)
        if touch:
            touch.draw()
        pygame.display.flip()
        clock.tick(fps)
        await asyncio.sleep(0)                             # a browser draws between frames
        frame += 1
    return True


ACCENT_RGB = {name: PALETTE[name] for name in ACCENTS}


def _icon(fr, name: str, x: float, y: float, size: int, rgb):
    """A little picture of a game for its card, size x size unipixels at (x, y)."""
    layer = fr.layer()
    pen = layer.plane(x, y, size / 10)
    if name == "rally":
        pen.rect(1, 2, 2, 7, (64, 210, 236))
        pen.rect(8, 4, 9, 9, (222, 100, 236))
        pen.disc(5.5, 4.5, 0.9, (255, 220, 70))
    elif name == "breaker":
        for row, colour in enumerate(((236, 72, 72), (250, 200, 64), (84, 210, 112))):
            for col in range(3):
                pen.rect(0.4 + col * 3.1, 0.6 + row * 1.6, 3.1 + col * 3.1, 1.8 + row * 1.6, colour)
        pen.disc(5, 6.6, 0.8, (250, 250, 255))
        pen.rect(3, 8.6, 7, 9.4, (70, 190, 110))
    elif name == "chess":
        from unit_chess import SPRITES
        sprite = SPRITES["N"]
        k = size / max(sprite.shape)
        rows = (np.arange(int(sprite.shape[0] * k)) / k).astype(int)
        cols = (np.arange(int(sprite.shape[1] * k)) / k).astype(int)
        layer.mask(int(x), int(y), sprite[rows][:, cols], (246, 240, 224))
    elif name == "racer":
        pen.rect(0, 3, 10, 7, (70, 72, 80))
        pen.rect(0, 4.85, 10, 5.15, (214, 214, 200))
        pen.rect(2, 3.6, 6, 6.4, (236, 72, 60))
        pen.rect(4.4, 4, 5.4, 6, (40, 50, 74))
    elif name == "hopper":
        pen.rect(0, 8.5, 10, 10, (70, 96, 48))
        for k in range(4):                                           # a spruce
            pen.rect(6.6 + k * 0.4, 2 + k * 1.6, 9.4 - k * 0.4, 3.8 + k * 1.6, (34, 92, 52))
        pen.rect(1, 4.5, 4.4, 6.5, (132, 88, 54))                    # a moose
        pen.rect(3.8, 3.5, 5.6, 5, (132, 88, 54))
        pen.rect(2.6, 2.4, 4.8, 3.1, (226, 206, 168))
        for lx in (1.3, 3.6):
            pen.rect(lx, 6.5, lx + 0.6, 8.5, (204, 188, 160))
    else:                                                            # kart
        pen.rect(1, 4, 9, 7, rgb)
        pen.rect(3.5, 2.5, 6.5, 4.5, (240, 210, 170))
        for wx in (1.2, 7):
            pen.rect(wx, 6.5, wx + 1.8, 9, (30, 30, 36))
    fr.stamp(layer)


def chooser_pixels(fr, names: list, selected: int, records, audio, clock: int):
    """The chooser on the unipixel grid: the title over a slow starfield, a card for each game
    with its picture and record, at the same heights as on the ordinary screen (so clicks fit)."""
    fr.gradient(0, 0, fr.cols, fr.rows, (28, 34, 76), (14, 18, 44))
    for i in range(60):                                              # stars drifting by
        sx = (i * 97.3 - clock * (0.2 + (i % 3) * 0.15)) % fr.cols
        sy = (i * 53.7) % fr.rows
        fr.rect(sx, sy, sx + 1, sy + 1, (200, 210, 255), 0.4 + 0.2 * (i % 3))
    row = fr.rows / ROWS                                             # unipixels per text row
    fr.centred(int(1.2 * row), "UNIT ARCADE", YELLOW, 3 if fr.text_width("UNIT ARCADE", 3) < fr.cols else 2,
               (40, 30, 0))
    fr.centred(int(5 * row), "GAMES WHOSE EVERY FRAME IS A UNIT", DIM_TEXT)
    x0, x1 = fr.cols * 9 / COLS, fr.cols * 71 / COLS
    for i, name in enumerate(names):
        _, _, line, extra, _ = GAMES[name]
        top, bottom = (CARD_TOP + CARD * i) * row, (CARD_TOP + CARD * (i + 1) - 0.4) * row
        accent = ACCENT_RGB[ACCENTS[i]]
        chosen = i == selected
        fr.rect(x0, top, x1, bottom, (28, 38, 70) if chosen else (16, 21, 40), 0.95)
        fr.frame(x0, top, x1, bottom, accent if chosen else tuple(c * 0.55 for c in accent), 2 if chosen else 1)
        size = int(bottom - top - 4)
        _icon(fr, name, x0 + 4, top + 2, size, accent)
        tx = x0 + size + 10
        fr.text(tx, top + 3, f"{i + 1} UNIT {name.upper()}", accent, shadow=SHADOW)
        fr.lines(tx, top + 10, [(f"{line} · {extra}", TEXT if chosen else DIM_TEXT)], x1 - tx - 3)
        note = card_record(name, records)
        if note:
            fr.text(x1 - 4 - fr.text_width(note), top + 3, note, GREEN)
        if chosen:
            fr.text(x0 - 8 + (clock // 8) % 2, top + 3, ">", accent)
    sound = "" if not audio or not audio.sounds else " · F8 SOUND " + ("OFF" if audio.muted else "ON")
    for k, text in enumerate((f"UP/DN ENTER, 1-{len(names)} OR CLICK TO PLAY" + ("" if WEB else " · Q QUITS"),
                              "F2 UNIPIXELS OFF" + sound)):
        fr.centred(int((24 + 1.2 * k) * row), text, BLUE)


async def chooser(window, scr, clock, audio: Audio | None = None, pads: Gamepads | None = None,
                  selected: int = 0, touch: Touch | None = None) -> str | None:
    """Pick a game: its number, a click, or ↑/↓ (or a pad) and Enter (or A)."""
    names = list(GAMES)
    was = set()
    records = load_records()

    def move(step):
        nonlocal selected
        selected = (selected + step) % len(names)
        if audio:
            audio.play("wall")

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return None
            if event.type in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEMOTION) and from_touch(event):
                continue                                   # a touch: handled as one below
            for action, value in touch.event(event) if touch else ():
                if action == "tap":
                    row = value[1] / scr.ch
                    for i, name in enumerate(names):
                        if CARD_TOP + CARD * i <= row < CARD_TOP + CARD * (i + 1):
                            return name
            button = pads.event(event) if pads else None
            if button == "a":
                return names[selected]
            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_q, pygame.K_ESCAPE) and not WEB:   # a web page stays open
                    return None
                if event.key == pygame.K_F8 and audio:
                    audio.toggle()
                if event.key == pygame.K_F2:
                    SCREEN.toggle()
                if event.key in (pygame.K_UP, pygame.K_w, pygame.K_LEFT, pygame.K_a):
                    move(-1)
                if event.key in (pygame.K_DOWN, pygame.K_s, pygame.K_RIGHT, pygame.K_d):
                    move(1)
                if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
                    return names[selected]
                for i, name in enumerate(names):
                    if event.unicode == str(i + 1):
                        return name
            if event.type == pygame.MOUSEBUTTONDOWN:
                row = event.pos[1] // scr.ch
                for i, name in enumerate(names):
                    if CARD_TOP + CARD * i <= row < CARD_TOP + CARD * (i + 1):
                        return name
            if event.type == pygame.MOUSEMOTION:
                row = event.pos[1] / scr.ch
                for i in range(len(names)):
                    if CARD_TOP + CARD * i <= row < CARD_TOP + CARD * (i + 1) - 0.4 and i != selected:
                        selected = i
        directions = pads.held() if pads else set()
        for d in directions - was:
            move(-1 if d in ("up", "left") else 1)
        was = directions
        window.fill(BACKGROUND)
        middle = lambda text: (COLS - len(text)) / 2  # noqa: E731
        title, sub = "U N I T   A R C A D E", "games whose every frame is a Unit"
        scr.put(3, middle(title), title, "yellow", True)
        scr.put(5, middle(sub), sub, None, dim=True)
        for i, name in enumerate(names):
            _, _, line, extra, _ = GAMES[name]
            y = CARD_TOP + CARD * i
            box = pygame.Rect(9 * scr.cw, y * scr.ch, 62 * scr.cw, int((CARD - 0.4) * scr.ch))
            chosen = i == selected
            pygame.draw.rect(window, FIELD if not chosen else (24, 33, 58), box, border_radius=10)
            pygame.draw.rect(window, PALETTE[ACCENTS[i]], box, 4 if chosen else 2, border_radius=10)
            if chosen:
                scr.put(y + 0.35, 10, "▶", ACCENTS[i], True)
            scr.put(y + 0.35, 12, f"{i + 1}", "yellow", True)
            scr.put(y + 0.35, 16, f"Unit {name.capitalize()}", ACCENTS[i], True)
            note = card_record(name, records)
            if note:
                scr.put(y + 0.35, 69 - len(note), note, "green", dim=True)
            scr.put(y + 1.35, 16, f"{line} · {extra}")
        sound = "" if not audio or not audio.sounds else " · F8 sound " + ("off" if audio.muted else "on")
        for row, text in ((23, f"↑/↓ Enter, 1-{len(names)} or click to play" + ("" if WEB else " · Q quits")),
                          (24, "W/S ↑/↓ ←/→ A/D move · P pause · U Units · gamepads work too"),
                          (25, "Breaker: mouse steers, wheel nudges a cell · Hopper: space jumps"),
                          (26, "Z: a 1:1 lens · F2 unipixels " + ("off" if SCREEN.on else "on") + sound)):
            scr.put(row, middle(text), text, "blue")
        if SCREEN.on:                                      # unipixels: the chooser drawn onto the grid
            fr = Pixels(*SCREEN.native(*window.get_size())[:2], BACKGROUND)
            chooser_pixels(fr, names, selected, records, audio, pygame.time.get_ticks() // 33)
            window.fill((0, 0, 0))
            SCREEN.show(pygame, window, fr)
        pygame.display.flip()
        clock.tick(30)
        await asyncio.sleep(0)


WEB_CELL = 25                             # in a browser: a 1000 x 700 canvas, which the page scales


async def arcade(game: str | None = None, cell: int | None = None, fps: int = 30,
                 screenshot: str | None = None, touch_shown: bool = False):
    """The arcade: the chooser, then each game, until the chooser quits. An async loop, so that
    the same code runs on the desktop (asyncio.run) and in a browser (pygbag)."""
    pygame.init()
    font_path, cw, ch = font_and_cell(cell or (WEB_CELL if WEB else fit_cell()))
    window = pygame.display.set_mode((COLS * cw, ROWS * ch))
    pygame.display.set_caption("Unit Arcade")
    scr, clock = PygameScreen(window, cw, ch, font_path), pygame.time.Clock()
    audio, pads = Audio(pygame), Gamepads(pygame)
    touch = Touch(pygame, window, shown=touch_shown)
    if screenshot:                          # e.g. --screenshot out.png breaker
        await play(window, scr, clock, game or "breaker", 1000, frames=240,
                   script={10: {ord(" ")}, 11: {ord(" ")}, 60: {ord("u")}}, audio=audio, pads=pads, touch=touch)
        pygame.image.save(window, screenshot)
        return
    choice, last = game, 0
    while True:
        choice = choice or await chooser(window, scr, clock, audio, pads, last, touch)
        if choice is None:
            break
        try:
            if not await play(window, scr, clock, choice, fps, audio=audio, pads=pads, touch=touch):
                break
        except Exception:                                  # one game failing must not end the arcade
            traceback.print_exc()
        last, choice = list(GAMES).index(choice), None
    pygame.quit()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("game", nargs="?", choices=list(GAMES))
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--cell", type=int, help="pixels per game unit (25 shows the field 625 x 625); "
                   "default: as large as the screen allows")
    p.add_argument("--screenshot", help="run a short scripted session and save a picture (testing)")
    p.add_argument("--touch", action="store_true", help="show the touch buttons from the start")
    args = p.parse_args(argv)
    asyncio.run(arcade(args.game, args.cell, args.fps, args.screenshot, args.touch))
    if not args.screenshot:
        sys.exit(0)


if __name__ == "__main__":
    main()
