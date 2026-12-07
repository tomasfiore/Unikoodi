"""Unipixels: a screen of cells that each have a colour and an opacity, drawn like an LED panel.

Any frame can be shown this way (`Unipixels.present`): it is resampled onto a grid of square
unipixels, each one taking the colour of the area it covers and an opacity from how much is lit
there (bright things solid, the dark background see-through), and every unipixel is laid over the
previous frame at its own opacity, so moving things leave a short glowing trail. Each frame is a
Unit: one palette code per unipixel (`codes_unit`), and the codes index `UNIPALETTE`, a Unit of
Colour cells: 240 colours (a 6-level cube and 24 greys), each at 8 opacities.

Resampling blurs text and thin lines, so a game can instead draw its own frame straight onto the
unipixel grid (`Pixels`: shapes, gradients and a 3 x 5 pixel font, in any colour and opacity) and
show it with `Unipixels.show`. Unit Kart does that from its 3D engine; every arcade game has a
`pixels(fr, game)` that does it in 2D.

One switch serves the whole arcade: `SCREEN.on` (F2, or the PIX touch button).
"""
from __future__ import annotations

import numpy as np

from unikoodi import Unit
from unikoodi.cells import Colour

LEVEL = 51
OPACITIES = 8
GREYS = 24
_cube = [(r * LEVEL, g * LEVEL, b * LEVEL) for r in range(6) for g in range(6) for b in range(6)]
_cube += [(v, v, v) for v in (8 + 10 * k for k in range(GREYS))]    # and a grey ramp, as xterm has
COLOURS = len(_cube)               # 240
PALETTE = Unit.from_values([Colour(*rgb) for rgb in _cube])
UNIPALETTE = Unit.from_values([Colour(*rgb, round(255 * (k + 1) / OPACITIES))
                               for rgb in _cube for k in range(OPACITIES)])
RGB_LUT = np.array(_cube, np.uint8)
UNI_LUT = np.array([(*rgb, round(255 * (k + 1) / OPACITIES)) for rgb in _cube for k in range(OPACITIES)],
                   np.uint8)
BAYER = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) + 0.5) / 16 - 0.5
CODE_BASE = 0x4E00                 # palette codes become characters from here (a text Unit)


_DITHER: dict = {}                      # (rows, cols) -> the tiled Bayer pattern, float32


def _dither(h: int, w: int) -> np.ndarray:
    d = _DITHER.get((h, w))
    if d is None:
        if len(_DITHER) > 16:
            _DITHER.clear()
        d = _DITHER[(h, w)] = (np.tile(BAYER, (h // 4 + 1, w // 4 + 1))[:h, :w] * 0.9).astype(np.float32)
    return d


def quantise(rgb: np.ndarray, dither: bool = True, crisp: np.ndarray | None = None) -> np.ndarray:
    """Float RGB (h, w, 3), 0-255 -> palette codes: the colour cube (0-215) or, for colours with
    little colour in them, the grey ramp (216-239); ordered-dithered if asked, so gradients keep,
    except where `crisp` (a bool mask) is true."""
    h, w, _ = rgb.shape
    rgb = rgb.astype(np.float32, copy=False)
    d = _dither(h, w) if dither else np.zeros((h, w), np.float32)
    if dither and crisp is not None:
        d = np.where(crisp, np.float32(0), d)
    q = np.clip(np.rint(rgb * np.float32(1 / LEVEL) + d[..., None]), 0, 5).astype(np.int32)
    cube = q[..., 0] * 36 + q[..., 1] * 6 + q[..., 2]
    r, gr, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]       # channel by channel: numpy is slow at
    grey = (r + gr + b) * np.float32(1 / 3)                 # reducing over a last axis of three
    g = np.clip(np.rint((grey - 8) * np.float32(0.1) + d), 0, GREYS - 1).astype(np.int32)
    greyish = (np.maximum(np.maximum(r, gr), b) - np.minimum(np.minimum(r, gr), b)) < 22
    return np.where(greyish, 216 + g, cube)


def codes_unit(codes: np.ndarray) -> Unit:
    """Palette codes as a text Unit, one character per cell (row-major). numpy's own UCS-4 strings
    make the characters (a browser's Python may have no utf-32 codec)."""
    flat = (codes.astype(np.uint32).ravel() + CODE_BASE).astype("<u4")
    return Unit.from_chars(str(flat.view(f"<U{flat.size}")[0]))


def unit_codes(unit: Unit) -> np.ndarray:
    text = unit.text
    return np.frombuffer(np.array(text, dtype=f"<U{len(text)}").tobytes(), "<u4").astype(np.int32) - CODE_BASE


UNI_LUT_F = UNI_LUT.astype(np.float32) / np.array([1, 1, 1, 255], np.float32)   # opacity 0-1


class Unipixels:
    """The arcade's unipixel screen: on or off, and what it needs from one frame to the next."""

    TARGET = 360                         # about this many unipixels across

    def __init__(self):
        self.on = False
        self.prev = None
        self.grille = None
        self.small = None
        self.unit = None                 # the last frame, as a Unit of palette codes

    def toggle(self) -> bool:
        self.on = not self.on
        self.prev = None
        return self.on

    def native(self, width: int, height: int, across: int = 200) -> tuple:
        """(columns, rows, unipixel size) for a frame drawn straight onto the grid: about
        `across` unipixels across, never under 3 screen pixels each."""
        p = max(3, width // across)
        return width // p, height // p, p

    def show(self, pygame, surface, fr: Pixels) -> tuple:
        """Paint a frame drawn on the grid, centred in the window, as the LED panel; (unipixel
        size, left, top) in window pixels, to map clicks back onto the frame."""
        codes = fr.codes()
        self.unit = codes_unit(codes)
        w, h = surface.get_size()
        p = max(1, min(w // fr.cols, h // fr.rows))
        origin = ((w - fr.cols * p) // 2, (h - fr.rows * p) // 2)
        self.paint(pygame, surface, codes, p, origin)
        return p, *origin

    def grid(self, width: int, height: int) -> tuple:
        """(columns, rows, unipixel size in screen pixels) for a window."""
        p = max(3, width // self.TARGET)
        return width // p, height // p, p

    def frame_codes(self, rgb: np.ndarray, background=(9, 12, 22)) -> np.ndarray:
        """Palette codes for a frame resampled to the grid (rows x cols x 3): its colours, and
        opacities from how far each unipixel stands out from the background."""
        diff = np.abs(rgb - np.asarray(background, np.float32))
        lift = np.maximum(np.maximum(diff[..., 0], diff[..., 1]), diff[..., 2])
        alpha = np.clip(0.28 + lift / 110, 0.28, 1.0)
        level = np.clip(np.rint(alpha * OPACITIES) - 1, 0, OPACITIES - 1).astype(np.int32)
        return quantise(rgb) * OPACITIES + level

    def present(self, pygame, surface, background=(9, 12, 22)):
        """Turn what is on `surface` into unipixels, in place (nothing if the screen is off)."""
        if not self.on:
            return
        w, h = surface.get_size()
        cols, rows, p = self.grid(w, h)
        small = pygame.transform.smoothscale(surface.subsurface((0, 0, cols * p, rows * p)), (cols, rows))
        rgb = pygame.surfarray.array3d(small).swapaxes(0, 1).astype(np.float32)
        codes = self.frame_codes(rgb, background)
        self.unit = codes_unit(codes)                     # the frame, as a Unit
        self.paint(pygame, surface, codes, p)

    def paint(self, pygame, surface, codes: np.ndarray, p: int, origin=(0, 0)):
        """Draw palette codes as an LED panel: each unipixel over the last frame at its opacity,
        with a dark grille between them."""
        rows, cols = codes.shape
        rgba = UNI_LUT_F[codes]
        alpha = rgba[..., 3:]
        if self.prev is None or self.prev.shape != (rows, cols, 3):
            self.prev = rgba[..., :3].copy()
        out = self.prev
        out += alpha * (rgba[..., :3] - out)                 # over the last frame, at its opacity
        if self.small is None or self.small.get_size() != (cols, rows):
            self.small = pygame.Surface((cols, rows))
        pygame.surfarray.blit_array(self.small, out.astype(np.uint8).swapaxes(0, 1))
        w, h = surface.get_size()
        x0, y0 = origin
        area = pygame.Rect(x0, y0, cols * p, rows * p)
        for margin in (pygame.Rect(0, 0, w, y0), pygame.Rect(0, area.bottom, w, h - area.bottom),
                       pygame.Rect(0, y0, x0, area.height), pygame.Rect(area.right, y0, w - area.right, area.height)):
            if margin.width > 0 and margin.height > 0:
                surface.fill((0, 0, 0), margin)
        pygame.transform.scale(self.small, area.size, surface.subsurface(area))   # straight into place
        if p >= 4:
            key = (cols, rows, p)
            if self.grille is None or self.grille[0] != key:
                g = pygame.Surface(area.size)
                g.fill((255, 0, 255))
                for c in range(cols + 1):
                    g.fill((0, 0, 0), (c * p, 0, 1, rows * p))
                for r in range(rows + 1):
                    g.fill((0, 0, 0), (0, r * p, cols * p, 1))
                g.set_colorkey((255, 0, 255))
                self.grille = (key, g)
            surface.blit(self.grille[1], origin)


SCREEN = Unipixels()                     # the arcade's one switch (F2)


# ---------------------------------------------------------------------------
# Drawing straight onto the grid
# ---------------------------------------------------------------------------

_FONT_ROWS = {
    "A": "010101111101101", "B": "110101110101110", "C": "011100100100011", "D": "110101101101110",
    "E": "111100110100111", "F": "111100110100100", "G": "011100101101011", "H": "101101111101101",
    "I": "111010010010111", "J": "001001001101010", "K": "101101110101101", "L": "100100100100111",
    "M": "101111111101101", "N": "110101101101101", "O": "010101101101010", "P": "110101110100100",
    "Q": "010101101110011", "R": "110101110101101", "S": "011100010001110", "T": "111010010010010",
    "U": "101101101101111", "V": "101101101101010", "W": "101101111111101", "X": "101101010101101",
    "Y": "101101010010010", "Z": "111001010100111", "0": "111101101101111", "1": "010110010010111",
    "2": "110001010100111", "3": "110001010001110", "4": "101101111001001", "5": "111100110001110",
    "6": "011100110101010", "7": "111001010010010", "8": "010101010101010", "9": "010101011001110",
    " ": "000000000000000", ".": "000000000000010", ":": "000010000010000", "-": "000000111000000",
    "/": "001001010100100", "!": "010010010000010", "?": "110001010000010", "<": "001010100010001",
    ">": "100010001010100", "'": "010010000000000", "+": "000010111010000", ",": "000000000010100",
    "(": "010100100100010", ")": "010001001001010", "=": "000111000111000", "_": "000000000000111",
    "*": "000101010101000", "[": "110100100100110", "]": "011001001001011", "#": "101111101111101",
    "%": "101001010100101", "@": "010101111100011", "|": "010010010010010", "~": "000011110000000",
    "Ä": "101000010111101", "Ö": "101000111101111", "Å": "010000010101111", "·": "000000010000000",
    "×": "000101010101000",
}
FONT = {ch: np.array([int(b) for b in bits], bool).reshape(5, 3) for ch, bits in _FONT_ROWS.items()}
PLAIN = str.maketrans({"●": "*", "○": "-", "■": "#", "□": "-", "…": "...", "½": "1/2", "←": "<", "→": ">",
                       "◀": "<", "▶": ">", "↑": "UP", "↓": "DN", "²": "2", "—": "-", "–": "-"})


# The arcade's colours, for text and panels on the grid
TEXT, DIM_TEXT = (220, 226, 240), (130, 140, 160)
YELLOW, GREEN, RED, BLUE = (250, 206, 72), (92, 214, 124), (238, 84, 84), (110, 140, 230)
CYAN, MAGENTA, WHITE = (72, 204, 228), (214, 104, 226), (240, 242, 250)
SHADOW = (0, 0, 0)


class Pixels:
    """One frame drawn straight onto the unipixel grid: a colour and an opacity per unipixel.

    Coordinates are unipixels (floats allowed; a shape covers the unipixels whose centres it
    holds). `plane` gives the same calls in a game's own units. The background is see-through
    (opacity `glow`), so what moves leaves a short trail over it; shapes are solid unless told.
    The scene is dithered, so its shades keep between the palette's colours; text, and sprites
    (drawn apart on a `layer` and laid on with `stamp`, with a dark outline so they stand out
    from whatever is behind them) stay crisp."""

    def __init__(self, cols: int, rows: int, background=(9, 12, 22), glow: float = 0.3):
        self.cols, self.rows = cols, rows
        self.rgb = np.empty((rows, cols, 3), np.float32)
        self.rgb[:] = background
        self.alpha = np.full((rows, cols), glow, np.float32)
        self.crisp = np.zeros((rows, cols), bool)
        self.sharp = False                       # a sprite layer: what is drawn on it stays crisp

    def _put(self, mask_ys, mask_xs, rgb, a, crisp: bool | None = None):
        crisp = self.sharp if crisp is None else crisp
        if a >= 1:
            self.rgb[mask_ys, mask_xs] = rgb
            self.alpha[mask_ys, mask_xs] = 1.0
            self.crisp[mask_ys, mask_xs] = crisp and np.ndim(rgb) == 1
        else:                                    # see-through: mixed over what is there
            self.rgb[mask_ys, mask_xs] += a * (np.asarray(rgb, np.float32) - self.rgb[mask_ys, mask_xs])
            self.alpha[mask_ys, mask_xs] = np.maximum(self.alpha[mask_ys, mask_xs], a)
            self.crisp[mask_ys, mask_xs] = False

    def layer(self) -> Pixels:
        """An empty, clear frame of the same size, to draw a sprite on (see `stamp`)."""
        sprite = Pixels(self.cols, self.rows, (0, 0, 0), 0.0)
        sprite.sharp = True
        return sprite

    def stamp(self, sprite: Pixels, outline=(10, 10, 14)):
        """Lay a sprite drawn on a `layer` over this frame, ringed by a one-unipixel outline."""
        drawn = sprite.alpha > 0
        if not drawn.any():
            return
        if outline is not None:
            ring = drawn.copy()
            ring[1:] |= drawn[:-1]
            ring[:-1] |= drawn[1:]
            ring[:, 1:] |= drawn[:, :-1]
            ring[:, :-1] |= drawn[:, 1:]
            ring &= ~drawn
            self.rgb[ring] = outline
            self.alpha[ring] = 1.0
            self.crisp[ring] = True
        self.rgb[drawn] = sprite.rgb[drawn]
        self.alpha[drawn] = np.maximum(self.alpha[drawn], sprite.alpha[drawn])
        self.crisp[drawn] = sprite.crisp[drawn]

    def _span(self, a: float, b: float, n: int) -> slice:
        return slice(max(0, int(round(a))), min(n, int(round(b))))

    def rect(self, x0, y0, x1, y1, rgb, a: float = 1.0):
        ys, xs = self._span(y0, y1, self.rows), self._span(x0, x1, self.cols)
        if ys.start < ys.stop and xs.start < xs.stop:
            self._put(ys, xs, rgb, a)

    def gradient(self, x0, y0, x1, y1, top, bottom, a: float = 1.0):
        """A rectangle shading from `top` colour to `bottom`."""
        ys, xs = self._span(y0, y1, self.rows), self._span(x0, x1, self.cols)
        n = ys.stop - ys.start
        if n <= 0 or xs.start >= xs.stop:
            return
        t = ((np.arange(n) + 0.5) / n)[:, None, None]
        colour = np.asarray(top, np.float32) + t * (np.asarray(bottom, np.float32) - np.asarray(top, np.float32))
        self._put(ys, xs, colour, a, crisp=False)

    def mask(self, x0: int, y0: int, inside: np.ndarray, rgb, a: float = 1.0, crisp: bool | None = None):
        """Colour the unipixels where `inside` (a bool array placed at x0, y0) is true."""
        h, w = inside.shape
        ya, yb, xa, xb = max(0, y0), min(self.rows, y0 + h), max(0, x0), min(self.cols, x0 + w)
        if ya >= yb or xa >= xb:
            return
        m = inside[ya - y0:yb - y0, xa - x0:xb - x0]
        ys, xs = np.nonzero(m)
        if len(ys):
            rgb = np.asarray(rgb, np.float32)
            if rgb.ndim == 3:                    # a colour per unipixel of the mask
                rgb = rgb[ya - y0:yb - y0, xa - x0:xb - x0][ys, xs]
            self._put(ys + ya, xs + xa, rgb, a, crisp)

    def disc(self, cx, cy, r, rgb, a: float = 1.0, ry=None):
        """A disc (an ellipse with `ry`)."""
        ry = r if ry is None else ry
        x0, y0 = int(np.floor(cx - r)), int(np.floor(cy - ry))
        xs = np.arange(x0, int(np.ceil(cx + r)) + 1) + 0.5
        ys = np.arange(y0, int(np.ceil(cy + ry)) + 1) + 0.5
        if r <= 0 or ry <= 0:
            return
        inside = ((xs[None, :] - cx) / r) ** 2 + ((ys[:, None] - cy) / ry) ** 2 <= 1
        self.mask(x0, y0, inside, rgb, a)

    def poly(self, points, rgb, a: float = 1.0):
        """A filled polygon (even-odd), [(x, y), ...]."""
        pts = np.asarray(points, np.float32)
        x0, y0 = int(np.floor(pts[:, 0].min())), int(np.floor(pts[:, 1].min()))
        x1, y1 = int(np.ceil(pts[:, 0].max())), int(np.ceil(pts[:, 1].max()))
        if x1 <= 0 or y1 <= 0 or x0 >= self.cols or y0 >= self.rows:
            return
        px = np.arange(x0, x1 + 1, dtype=np.float32)[None, :] + 0.5
        py = np.arange(y0, y1 + 1, dtype=np.float32)[:, None] + 0.5
        inside = np.zeros((y1 - y0 + 1, x1 - x0 + 1), bool)
        for (xa, ya), (xb, yb) in zip(pts, np.roll(pts, -1, axis=0)):
            if ya == yb:
                continue
            crosses = (ya > py) != (yb > py)
            at = xa + (py - ya) * (xb - xa) / (yb - ya)
            inside ^= crosses & (px < at)
        self.mask(x0, y0, inside, rgb, a)

    def line(self, x0, y0, x1, y1, rgb, width: float = 1.0, a: float = 1.0):
        dx, dy = x1 - x0, y1 - y0
        n = max(1e-6, (dx * dx + dy * dy) ** 0.5)
        ox, oy = -dy / n * width / 2, dx / n * width / 2
        self.poly([(x0 + ox, y0 + oy), (x1 + ox, y1 + oy), (x1 - ox, y1 - oy), (x0 - ox, y0 - oy)], rgb, a)

    def frame(self, x0, y0, x1, y1, rgb, width: int = 1, a: float = 1.0):
        """The outline of a rectangle."""
        self.rect(x0, y0, x1, y0 + width, rgb, a)
        self.rect(x0, y1 - width, x1, y1, rgb, a)
        self.rect(x0, y0 + width, x0 + width, y1 - width, rgb, a)
        self.rect(x1 - width, y0 + width, x1, y1 - width, rgb, a)

    @staticmethod
    def text_width(s: str, size: int = 1) -> int:
        return max(0, len(s.translate(PLAIN)) * 4 * size - size)

    def text(self, x, y, s: str, rgb, size: int = 1, shadow=None, a: float = 1.0):
        """Text in the 3 x 5 pixel font, `size` unipixels a font pixel; upper case only."""
        x, y = int(round(x)), int(round(y))
        if shadow is not None:
            self.text(x + size, y + size, s, shadow, size, None, a)
        for i, ch in enumerate(s.translate(PLAIN).upper()):
            bits = FONT.get(ch)
            if bits is None:
                continue
            if size > 1:
                bits = bits.repeat(size, 0).repeat(size, 1)
            self.mask(x + i * 4 * size, y, bits, rgb, a, crisp=True)

    def centred(self, y, s: str, rgb, size: int = 1, shadow=None, x0: float = 0, x1: float | None = None):
        x1 = self.cols if x1 is None else x1
        self.text((x0 + x1 - self.text_width(s, size)) / 2, y, s, rgb, size, shadow)

    def square(self, margin: int | None = None) -> tuple:
        """(x0, y0, side) of the playing field: the biggest square at the left, with a margin;
        the panel goes from x0 + side + margin on."""
        m = max(2, self.rows // 40) if margin is None else margin
        side = min(self.rows - 2 * m, self.cols * 2 // 3)
        return m, (self.rows - side) // 2, side

    def lines(self, x: float, y: float, items, width: float | None = None, gap: int = 7) -> float:
        """Lines of text from (x, y), each (text, colour) or None for a blank line, cut to fit
        `width` unipixels; the row after the last."""
        chars = None if width is None else max(0, int(width + 1) // 4)
        for item in items:
            if item and y + 5 <= self.rows:
                text, colour = item
                text = text.translate(PLAIN)
                self.text(x, y, text if chars is None else text[:chars], colour)
            y += gap
        return y

    def dialog(self, x0: float, x1: float, y: float, title: str, items: list, accent=(250, 206, 72)):
        """A box centred between x0 and x1 from row y: a big title and lines of text."""
        size = 2 if self.text_width(title, 2) + 8 <= x1 - x0 else 1
        width = max([self.text_width(title, size)] + [self.text_width(t) for t in items]) + 10
        width = min(width, x1 - x0)
        bx0 = (x0 + x1 - width) / 2
        height = 5 * size + 9 + 7 * len(items)
        self.rect(bx0, y, bx0 + width, y + height, (12, 16, 30), 0.92)
        self.frame(bx0, y, bx0 + width, y + height, accent)
        self.centred(y + 4, title, accent, size, (0, 0, 0), bx0, bx0 + width)
        for i, line in enumerate(items):
            self.centred(y + 5 * size + 8 + 7 * i, line, (220, 226, 240), 1, None, bx0, bx0 + width)

    def plane(self, x0: float, y0: float, scale: float, clip=None) -> Plane:
        return Plane(self, x0, y0, scale, clip)


    def codes(self) -> np.ndarray:
        """The frame as unipixel palette codes: colour and opacity."""
        level = np.clip(np.rint(self.alpha * OPACITIES) - 1, 0, OPACITIES - 1).astype(np.int32)
        rgb = np.clip(self.rgb, 0, 255)
        colour = quantise(rgb, crisp=self.crisp)              # one pass: crisp unipixels undithered
        return colour * OPACITIES + level


class Plane:
    """A game's own coordinates on a Pixels frame: unipixel = (x0, y0) + scale * game units,
    clipped to `clip` (x0, y0, x1, y1 in unipixels) if given."""

    def __init__(self, fr: Pixels, x0: float, y0: float, scale: float, clip=None):
        self.fr, self.x0, self.y0, self.s = fr, x0, y0, scale
        self.clip = clip

    def px(self, x, y) -> tuple:
        return self.x0 + x * self.s, self.y0 + y * self.s

    def on(self, fr: Pixels) -> Plane:
        """This plane's coordinates on another frame (a sprite layer of the same size)."""
        return Plane(fr, self.x0, self.y0, self.s, self.clip)

    def _call(self, name, *args, **kw):
        if self.clip is None:
            return getattr(self.fr, name)(*args, **kw)
        cx0, cy0, cx1, cy1 = (int(round(v)) for v in self.clip)
        sub = Pixels.__new__(Pixels)
        sub.cols, sub.rows = max(0, cx1 - cx0), max(0, cy1 - cy0)
        sub.rgb, sub.alpha = self.fr.rgb[cy0:cy1, cx0:cx1], self.fr.alpha[cy0:cy1, cx0:cx1]
        sub.crisp, sub.sharp = self.fr.crisp[cy0:cy1, cx0:cx1], self.fr.sharp
        return getattr(sub, name)(*_shift(name, args, -cx0, -cy0), **kw)

    def rect(self, x0, y0, x1, y1, rgb, a: float = 1.0):
        self._call("rect", *self.px(x0, y0), *self.px(x1, y1), rgb, a)

    def gradient(self, x0, y0, x1, y1, top, bottom, a: float = 1.0):
        self._call("gradient", *self.px(x0, y0), *self.px(x1, y1), top, bottom, a)

    def disc(self, cx, cy, r, rgb, a: float = 1.0, ry=None):
        self._call("disc", *self.px(cx, cy), r * self.s, rgb, a, None if ry is None else ry * self.s)

    def poly(self, points, rgb, a: float = 1.0):
        self._call("poly", [self.px(x, y) for x, y in points], rgb, a)

    def line(self, x0, y0, x1, y1, rgb, width: float = 0.1, a: float = 1.0):
        self._call("line", *self.px(x0, y0), *self.px(x1, y1), rgb, max(1.0, width * self.s), a)


def _shift(name: str, args: tuple, dx: float, dy: float) -> tuple:
    """A drawing call's arguments moved by (dx, dy) unipixels."""
    if name == "poly":
        return ([(x + dx, y + dy) for x, y in args[0]], *args[1:])
    if name in ("rect", "gradient", "line"):
        x0, y0, x1, y1, *rest = args
        return (x0 + dx, y0 + dy, x1 + dx, y1 + dy, *rest)
    cx, cy, *rest = args                                   # disc
    return (cx + dx, cy + dy, *rest)
