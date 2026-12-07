"""Unit Kart: a kart race seen from just behind your kart, on a screen of ASCII characters, with a
3D engine underneath tracking everything in metres.

    pip install pygame-ce numpy               # or: pip install pygame numpy
    python examples/unit_kart.py              # a menu: track, speed, screen
    python examples/unit_kart.py --track 2 --screen unipixel
    python examples/unit_kart.py --demo       # a computer race printed as ASCII frames

Six drivers, three laps, three circuits (a meadow ring, desert dunes, a frozen line). Arrows or
WASD drive; Space hops, and held while you steer it drifts (hop and steer in either order): hold
the drift and sparks turn blue, then orange, and letting go fires a mini-turbo. At speed the grip
turns wide and a drift turns tight, so each circuit's hairpins are taken fastest drifting. E, X
or Ctrl uses an item: a Turbo, an Orb that runs along the track to the kart ahead, or a Slick
dropped behind you. V changes the view (behind the kart, from the driver's seat, from high
behind), T switches the screen, P pauses, U shows the Units, Esc goes back.

**The engine is 3D.** Every kart has a position, a height and a vertical speed in metres; ramps
throw karts into the air and their shadows stay on the ground. The camera is a real camera
(position, yaw, pitch, field of view), and every cell of the screen casts a ray from it: a ray
that meets the ground plane (z = 0) reads the track's surface where it lands, which is what gives
the track its sweep to the horizon; a ray that meets a model (karts, item boxes, trees, tyre
stacks, the start gate are built from boxes) is shaded by the face it hits, lit by the sun, and a
depth buffer keeps the nearest. Distant things fade into the haze; mountains, clouds and the sun
sit at the horizon and turn with the camera.

**Two screens, one engine.** On the ASCII screen every cell is a printable ASCII character with a
foreground and a background colour; brightness picks the character from " .:-=+*#%@", and the
track has its textures (mowed stripes, kerbs, chequers, boost chevrons). On the unipixel screen
every cell is a unipixel: a colour and an opacity, drawn like an LED panel, each unipixel laid
over the last frame at its own opacity (solid things are opaque, haze, sparks and flames are
not, so they glow and trail).

**Everything is a Unit**, as in Unit Racer:

    track     design                    -> track Unit (625 x 625 surfaces), line Unit (centre line)
    input     held keys                 -> controls Unit
    driver    kart, line, karts, items  -> controls Unit, for each computer driver
    kart      kart, controls, track     -> kart Unit (position, height, speed, drift, items)
    items     items, boxes, karts       -> items Unit (orbs, slicks), boxes Unit, karts
    contact   karts, scenery            -> karts, pushed apart
    race      race, karts               -> race Unit (countdown, clock, places)
    camera    camera, kart              -> camera Unit
    render    all of them               -> screen Units: characters, foreground and background codes
                                           (ASCII), or unipixel codes; both index palette Units of
                                           Colour cells

A kart's position is seven base-5 digits per axis in centimetres, its heading five digits of a
turn, its speed five digits of 2 cm/s (Layout's "fixed" fields).
"""
from __future__ import annotations

import argparse
import asyncio
import functools
import math
import random
import time

import numpy as np
from unitgame import RECORDS, WEB, Layout, font_file, load_records, save_records
from unitpixel import (
    COLOURS,
    FONT,
    OPACITIES,
    PALETTE,
    RGB_LUT,
    SCREEN,
    UNIPALETTE,
    codes_unit,
    quantise,
    unit_codes,
)

from unikoodi import Unit

FPS = 30
DT = 1 / FPS
TAU = 2 * math.pi
MAP_LEVELS = 4                     # base-5 digits per axis of the track map...
MAP = 5 ** MAP_LEVELS              # ...625 x 625 texels of one metre
LAPS = 3
KARTS = 6
HALF = 7.0                         # half the road's width, metres
KERB = 1.4                         # kerb width outside the road
NEAR = 15                          # metres from the centre line the station map covers
GRAVITY = 22.0                     # m/s², arcade gravity
FAR = 320.0                        # metres: the haze is complete here
SCENERY_FAR = 190.0                # trees, rocks and signs are drawn this far (already half in haze)
CLASSES = {"easy": 19.0, "normal": 23.0, "fast": 27.0}   # top speeds on the road, m/s

# ---------------------------------------------------------------------------
# Surfaces, themes and circuits
# ---------------------------------------------------------------------------

# code: (grip, top speed share). "w" is deep water: a kart that lands in it sinks and is put back.
SURFACES = {"r": (1.0, 1.0), "k": (1.0, 0.97), "f": (1.0, 1.0), "b": (1.0, 1.0), "j": (1.0, 1.0),
            "i": (0.3, 1.0), "w": (1.0, 0.3), "g": (0.8, 0.55), "s": (0.65, 0.45), "n": (0.6, 0.5),
            "d": (0.85, 0.7)}
ROAD = set("rkfbji")

THEMES = {
    "meadow": dict(offroad="g", sky=((70, 125, 215), (180, 215, 245)), haze=(190, 214, 236),
                   mountains=(92, 120, 156), caps=True, clouds=True, stars=False, sun=(0.9, 0.42),
                   road=(92, 92, 102), ground=((62, 150, 62), (78, 168, 70)), scenery=("tree", "tree", "bush"),
                   patch="d"),
    "dunes": dict(offroad="s", sky=((222, 120, 80), (250, 205, 150)), haze=(242, 200, 160),
                  mountains=(156, 92, 78), caps=False, clouds=True, stars=False, sun=(2.4, 0.16),
                  road=(118, 104, 96), ground=((214, 178, 118), (204, 166, 108)), scenery=("cactus", "rock"),
                  patch="d"),
    "frost": dict(offroad="n", sky=((14, 20, 52), (64, 86, 140)), haze=(92, 112, 152),
                  mountains=(176, 190, 216), caps=True, clouds=False, stars=True, sun=(4.0, 0.5),
                  road=(82, 92, 116), ground=((222, 230, 244), (208, 218, 238)), scenery=("pine", "pine", "icerock"),
                  patch="i"),
}

# Circuits: control points (metres, inside the 625 m map), then features at fractions of a lap.
# Each has two hairpins, a finger of road into the infield and back (about 16 m round its tip):
# too tight for the grip at full speed, so they are where a drift pays.
TRACKS = [
    dict(name="Meadow Ring", theme="meadow", seed=11,
         points=[(110, 150), (300, 95), (368, 103), (354, 222), (388, 226), (402, 107), (470, 115), (545, 245),
                 (495, 350), (395, 360), (340, 455), (420, 535), (295, 560), (246, 545), (273, 459),
                 (240, 449), (214, 535), (165, 520), (95, 405), (150, 300), (85, 225)],
         boosts=[0.30, 0.74], ramps=[0.53], ice=[], boxes=[0.10, 0.44, 0.83]),
    dict(name="Dune Run", theme="dunes", seed=23,
         points=[(95, 95), (163, 89), (173, 199), (207, 196), (197, 86), (265, 80), (300, 195), (395, 135),
                 (540, 170), (560, 320), (455, 335), (525, 455), (445, 560), (391, 539), (427, 446),
                 (396, 433), (359, 526), (305, 505), (200, 560), (80, 470), (155, 330), (70, 235)],
         boosts=[0.22, 0.62, 0.9], ramps=[0.40], ice=[], boxes=[0.08, 0.35, 0.70]),
    dict(name="Frost Line", theme="frost", seed=37,
         points=[(90, 300), (118, 217), (222, 252), (233, 220), (128, 185), (150, 120), (320, 70), (380, 200),
                 (520, 90), (572, 262), (470, 380), (560, 520), (380, 572), (348, 516), (444, 462), (427, 432),
                 (332, 486), (300, 430), (200, 545), (80, 480)],
         boosts=[0.47], ramps=[0.80], ice=[(0.15, 0.24), (0.58, 0.66)], boxes=[0.12, 0.52, 0.72]),
]


def _closed_spline(points: np.ndarray, per_metre: float = 1.0) -> np.ndarray:
    """A closed Catmull-Rom curve through the points, resampled to one point per metre."""
    p = np.asarray(points, float)
    n = len(p)
    dense = []
    for i in range(n):
        p0, p1, p2, p3 = p[i - 1], p[i], p[(i + 1) % n], p[(i + 2) % n]
        steps = max(8, int(np.linalg.norm(p2 - p1) * 2))
        t = np.linspace(0, 1, steps, endpoint=False)[:, None]
        dense.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
                            + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    dense = np.concatenate(dense)
    seg = np.linalg.norm(np.diff(np.vstack([dense, dense[:1]]), axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    total = s[-1]
    count = int(total * per_metre)
    at = np.linspace(0, total, count, endpoint=False)
    closed = np.vstack([dense, dense[:1]])
    return np.stack([np.interp(at, s, closed[:, 0]), np.interp(at, s, closed[:, 1])], axis=1)


def _parts(levels: int):
    v = np.arange(5 ** levels, dtype=np.int64)
    y_part, x_part = np.zeros_like(v), np.zeros_like(v)
    for k in range(levels):
        digit = (v // 5 ** (levels - 1 - k)) % 5
        y_part += digit * 5 ** (2 * levels - 1 - 2 * k)
        x_part += digit * 5 ** (2 * levels - 2 - 2 * k)
    return y_part, x_part


MAP_Y, MAP_X = _parts(MAP_LEVELS)
MAP_ORDER = MAP_Y[:, None] + MAP_X[None, :]          # row-major texel -> track Unit order


class World:
    """What the engine reads of one circuit, decoded from its Units once: the surface map, the
    centre line, the station (nearest line point) and lateral offset near the road, the scenery
    and the item boxes."""

    def __init__(self, index: int, track: Unit, line: Unit, scenery: Unit):
        design = TRACKS[index]
        self.index, self.design, self.theme = index, design, THEMES[design["theme"]]
        self.track, self.line_unit, self.scenery_unit = track, line, scenery
        codes = np.frombuffer(track.text.encode("ascii"), np.uint8)
        self.surface = codes[MAP_ORDER]                                   # [y, x] row-major
        flat = np.array(line.values(padded=False), np.int64).reshape(-1, 2)
        self.line = flat / 100.0                                          # metres
        self.n = len(self.line)
        nxt = np.roll(self.line, -1, axis=0)
        tangent = nxt - self.line
        self.tangent = tangent / np.linalg.norm(tangent, axis=1, keepdims=True)
        self.station, self.lateral = _station_map(self.line, self.tangent)
        values = np.array(scenery.values(padded=False), np.int64).reshape(-1, 5)
        self.objects = [(SCENERY_KINDS[k], x / 100, y / 100, yaw * TAU / 3125, s / 100)
                        for k, x, y, yaw, s in values]
        self.solid = np.array([(x, y, MODELS[kind].radius * s) for kind, x, y, _, s in self.objects
                               if MODELS[kind].solid], float).reshape(-1, 3)
        self.boxes = []                                                   # item boxes: (x, y)
        for frac in design["boxes"]:
            i = int(frac * self.n)
            normal = np.array([-self.tangent[i][1], self.tangent[i][0]])
            for lane in (-4.5, -1.5, 1.5, 4.5):
                self.boxes.append(tuple(self.line[i] + normal * lane))
        self.boxes = np.array(self.boxes)
        self.minimap = None

    def surface_at(self, x: float, y: float) -> str:
        tx, ty = int(x), int(y)
        if 0 <= tx < MAP and 0 <= ty < MAP:
            return chr(self.surface[ty, tx])
        return self.theme["offroad"]

    def nearest(self, x: float, y: float, near: int | None = None, window: int = 60) -> int:
        """The centre-line point nearest (x, y): around `near` if given, else anywhere."""
        if near is None:
            d = np.sum((self.line - (x, y)) ** 2, axis=1)
            return int(np.argmin(d))
        idx = (np.arange(near - window, near + window + 1)) % self.n
        d = np.sum((self.line[idx] - (x, y)) ** 2, axis=1)
        return int(idx[np.argmin(d)])

    def dry_station(self, station: int) -> int:
        """Where a kart that fell in is put back: the first point at or after `station` whose road
        is dry across its whole width, and a few metres on (water is always carried across)."""
        for ahead in range(0, 80):
            s = (station + ahead) % self.n
            if all(self.surface_at(*self.point(s, lat)[:2]) != "w" for lat in (-HALF, 0.0, HALF)):
                return (s + 4) % self.n
        return station

    def point(self, station: float, lateral: float = 0.0) -> tuple:
        i = int(station) % self.n
        t = self.tangent[i]
        p = self.line[i] + np.array([-t[1], t[0]]) * lateral
        return float(p[0]), float(p[1]), math.atan2(t[1], t[0])


def _station_map(line: np.ndarray, tangent: np.ndarray):
    """For every texel within NEAR metres of the centre line: the nearest line point and the
    signed offset from it (left positive); -1 and NaN elsewhere."""
    best = np.full((MAP, MAP), np.inf, np.float32)
    station = np.full((MAP, MAP), -1, np.int32)
    lateral = np.full((MAP, MAP), np.nan, np.float32)
    r = NEAR + 1
    offsets = np.arange(-r, r + 1)
    for i, (px, py) in enumerate(line):
        x0, y0 = int(px), int(py)
        xs, ys = np.clip(x0 + offsets, 0, MAP - 1), np.clip(y0 + offsets, 0, MAP - 1)
        dx = xs[None, :] + 0.5 - px
        dy = ys[:, None] + 0.5 - py
        d2 = dx * dx + dy * dy
        sub = best[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]
        d2 = d2[:sub.shape[0], :sub.shape[1]]
        closer = (d2 < sub) & (d2 <= NEAR * NEAR)
        if closer.any():
            sub[closer] = d2[closer]
            station[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1][closer] = i
            tx, ty = tangent[i]
            lat = (-ty * dx + tx * dy)[:sub.shape[0], :sub.shape[1]]      # left of the tangent
            lateral[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1][closer] = lat[closer]
    return station, lateral


# ---------------------------------------------------------------------------
# Models: everything solid is a few boxes, in metres (x forward, y left, z up)
# ---------------------------------------------------------------------------

class Model:
    """Boxes (material, x0, x1, y0, y1, z0, z1[, texture]); a bounding sphere for culling, and a
    collision radius for the solid ones."""

    def __init__(self, boxes, solid: bool = False, radius: float | None = None):
        self.materials = [b[0] for b in boxes]
        self.textures = [b[7] if len(b) > 7 else None for b in boxes]
        self.lo = np.array([[b[1], b[3], b[5]] for b in boxes], float)
        self.hi = np.array([[b[2], b[4], b[6]] for b in boxes], float)
        self.centre = np.array([0.0, 0.0, (self.lo[:, 2].min() + self.hi[:, 2].max()) / 2])
        corners = np.concatenate([self.lo, self.hi])
        self.extent = float(np.max(np.linalg.norm(np.maximum(abs(self.lo - self.centre),
                                                              abs(self.hi - self.centre)), axis=1)))
        self.solid = solid
        self.radius = radius if radius is not None else float(np.max(np.abs(corners[:, :2])))
        lo, hi = self.lo.min(0), self.hi.max(0)
        self.box_lo, self.box_hi = lo.astype(np.float32), hi.astype(np.float32)
        pick = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])      # 8 corners
        both = np.stack([self.lo, self.hi], axis=1)                                     # (boxes, 2, 3)
        self.box_corners = both[:, pick, [0, 1, 2]]                                     # (boxes, 8, 3)
        self.lo_t, self.hi_t = self.lo.T.astype(np.float32), self.hi.T.astype(np.float32)
        self.corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        self.top = float(self.hi[:, 2].max())


def _kart_boxes():
    wheels = []
    for x0, x1, inner, outer, h in ((0.38, 0.82, 0.52, 0.80, 0.40), (-0.86, -0.38, 0.55, 0.88, 0.46)):
        wheels += [("tyre", x0, x1, inner, outer, 0.0, h), ("tyre", x0, x1, -outer, -inner, 0.0, h)]
    return [("body", -0.85, 0.85, -0.55, 0.55, 0.18, 0.45), ("body", 0.85, 1.25, -0.38, 0.38, 0.18, 0.36),
            ("body", -1.06, -0.86, -0.64, 0.64, 0.56, 0.68), ("trim", -1.0, -0.88, -0.08, 0.08, 0.40, 0.56),
            ("seat", -0.62, -0.40, -0.32, 0.32, 0.45, 0.95), ("suit", -0.42, 0.04, -0.27, 0.27, 0.45, 0.90),
            ("helmet", -0.32, 0.06, -0.18, 0.18, 0.90, 1.26), ("visor", 0.06, 0.09, -0.13, 0.13, 1.0, 1.14),
            ("dark", 0.20, 0.28, -0.20, 0.20, 0.58, 0.76), ("trim", 0.28, 0.40, -0.05, 0.05, 0.45, 0.62),
            *wheels]


def _tiers(material, widths, z0, step, trunk=True, caps=None):
    boxes = [("bark", -0.22, 0.22, -0.22, 0.22, 0.0, z0 + 0.2)] if trunk else []
    z = z0
    for w in widths:
        boxes.append((material, -w, w, -w, w, z, z + step))
        if caps:
            boxes.append((caps, -w * 0.8, w * 0.8, -w * 0.8, w * 0.8, z + step, z + step + 0.12))
        z += step * 0.9
    return boxes


MODELS = {
    "kart": Model(_kart_boxes(), radius=0.95),
    # Your own kart seen from the driver's seat: no driver in the way.
    "kart_seat": Model([b for b in _kart_boxes() if b[0] not in ("seat", "suit", "helmet", "visor")]
                       + [("dark", 0.30, 0.36, -0.24, 0.24, 0.66, 0.80)], radius=0.95),
    "itembox": Model([("rainbow", -0.6, 0.6, -0.6, 0.6, -0.6, 0.6, "?")]),
    "orb": Model([("orb", -0.32, 0.32, -0.32, 0.32, -0.32, 0.32)]),
    "tree": Model(_tiers("leaf", (1.5, 1.1, 0.6), 1.4, 1.3), solid=True, radius=0.5),
    "bush": Model([("leaf2", -0.9, 0.9, -0.9, 0.9, 0.0, 0.8), ("leaf", -0.5, 0.6, -0.6, 0.5, 0.7, 1.15)]),
    "pine": Model(_tiers("pine", (1.6, 1.2, 0.8, 0.4), 0.9, 1.3, caps="snow"), solid=True, radius=0.5),
    "cactus": Model([("cactus", -0.3, 0.3, -0.3, 0.3, 0.0, 3.0), ("cactus", -0.2, 0.2, 0.3, 1.0, 1.2, 1.5),
                     ("cactus", -0.2, 0.2, 0.72, 1.0, 1.5, 2.4), ("cactus", -0.2, 0.2, -0.9, -0.3, 1.6, 1.9),
                     ("cactus", -0.2, 0.2, -0.9, -0.62, 1.9, 2.6)], solid=True, radius=0.45),
    "rock": Model([("rock", -1.3, 1.1, -1.0, 1.2, 0.0, 1.1), ("rock", -0.7, 0.8, -0.6, 0.7, 1.0, 1.7)],
                  solid=True, radius=1.2),
    "icerock": Model([("ice", -1.2, 1.0, -0.9, 1.1, 0.0, 1.3), ("ice", -0.5, 0.6, -0.5, 0.5, 1.2, 2.2)],
                     solid=True, radius=1.1),
    "tyres": Model([("tyreR", -0.45, 0.45, -0.45, 0.45, 0.0, 0.36), ("tyreW", -0.45, 0.45, -0.45, 0.45, 0.36, 0.72),
                    ("tyreR", -0.45, 0.45, -0.45, 0.45, 0.72, 1.08)], solid=True, radius=0.55),
    "sign_l": Model([("post", -0.08, 0.08, -1.3, -1.1, 0.0, 0.8), ("post", -0.08, 0.08, 1.1, 1.3, 0.0, 0.8),
                     ("sign", -0.12, 0.12, -1.6, 1.6, 0.8, 2.0, "<")], solid=True, radius=0.4),
    "sign_r": Model([("post", -0.08, 0.08, -1.3, -1.1, 0.0, 0.8), ("post", -0.08, 0.08, 1.1, 1.3, 0.0, 0.8),
                     ("sign", -0.12, 0.12, -1.6, 1.6, 0.8, 2.0, ">")], solid=True, radius=0.4),
    "gate": Model([("gate", -0.5, 0.5, HALF + 2.5, HALF + 3.5, 0.0, 6.0),
                   ("gate", -0.5, 0.5, -HALF - 3.5, -HALF - 2.5, 0.0, 6.0),
                   ("banner", -0.35, 0.35, -HALF - 3.5, HALF + 3.5, 6.0, 7.6, "UNIT KART")], radius=0.0),
}
SCENERY_KINDS = ["tree", "bush", "pine", "cactus", "rock", "icerock", "tyres", "sign_l", "sign_r", "gate"]

MATERIALS = {
    "trim": (70, 70, 80), "seat": (60, 60, 70), "suit": (236, 236, 240), "helmet": (250, 250, 250),
    "visor": (20, 30, 60), "dark": (40, 40, 46), "tyre": (44, 44, 50), "bark": (110, 76, 48),
    "leaf": (52, 140, 60), "leaf2": (70, 160, 64), "pine": (36, 100, 70), "snow": (240, 244, 252),
    "cactus": (70, 150, 80), "rock": (150, 112, 92), "ice": (170, 215, 240), "tyreR": (210, 40, 40),
    "tyreW": (235, 235, 235), "post": (90, 90, 96), "sign": (250, 210, 40), "gate": (230, 230, 236),
    "banner": (30, 50, 150), "orb": (90, 240, 255),
}

# The drivers (originals): name and kart colour. You are Pip, the cube from Unit Hopper.
DRIVERS = [("Pip", (60, 210, 232)), ("Rook", (240, 140, 40)), ("Volt", (240, 222, 52)),
           ("Moss", (84, 196, 84)), ("Ember", (228, 62, 52)), ("Nova", (176, 96, 236))]


# ---------------------------------------------------------------------------
# Process: track
# ---------------------------------------------------------------------------

def _curvature(tangent: np.ndarray, span: int = 10) -> np.ndarray:
    """Signed turn per metre around each line point (positive: turning left)."""
    ang = np.arctan2(tangent[:, 1], tangent[:, 0])
    d = (np.roll(ang, -span) - np.roll(ang, span) + np.pi) % TAU - np.pi
    return d / (2 * span)


def _window_max(values: np.ndarray, a: int, b: int) -> float:
    return float(values[np.arange(a, b) % len(values)].max())


def _straight_near(bend: np.ndarray, frac: float, before: int, after: int) -> int:
    """The line point within 12% of a lap of `frac` with the straightest road around it."""
    n = len(bend)
    centre = int(frac * n)
    candidates = range(centre - int(0.12 * n), centre + int(0.12 * n), 3)
    return min(candidates, key=lambda i: (_window_max(bend, i - before, i + after), abs(i - centre))) % n


@functools.lru_cache(maxsize=4)
def track_process(index: int) -> tuple:
    """A circuit as Units: the track Unit (625 x 625 surface characters, a depth-8 Unit whose
    paths interleave row and column digits), the line Unit (centre-line points, centimetres)
    and the scenery Unit (kind, x, y, yaw, scale per object)."""
    design = TRACKS[index]
    theme = THEMES[design["theme"]]
    rng = np.random.default_rng(design["seed"])
    line = _closed_spline(design["points"])
    n = len(line)
    tangent = np.roll(line, -1, axis=0) - line
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    # The start line goes on the straightest stretch: the grid (up to 40 m behind it) and the run
    # away from it (60 m) as straight as the circuit allows.
    bend = np.abs(_curvature(tangent))
    start = int(np.argmin([_window_max(bend, i - 45, i + 60) for i in range(n)]))
    line, tangent = np.roll(line, -start, axis=0), np.roll(tangent, -start, axis=0)
    bend = np.roll(bend, -start)
    station, lateral = _station_map(line, tangent)
    near = station >= 0
    surf = np.full((MAP, MAP), ord(theme["offroad"]), np.uint8)
    yy, xx = np.mgrid[0:MAP, 0:MAP]
    blocked = near.copy()                               # keep patches and ponds off the track
    for _ in range(40):
        if blocked.all():
            break
        cx, cy, r = rng.uniform(30, MAP - 30), rng.uniform(30, MAP - 30), rng.uniform(8, 24)
        blob = (xx - cx) ** 2 / r ** 2 + (yy - cy) ** 2 / (r * rng.uniform(0.5, 1.0)) ** 2 < 1
        if (blob & blocked).any():
            continue
        surf[blob] = ord(theme["patch"] if rng.random() < 0.75 or theme["patch"] == "i" else "w")
        blocked |= blob
    alat = np.abs(lateral)
    surf[near & (alat <= HALF)] = ord("r")
    surf[near & (alat > HALF) & (alat <= HALF + KERB)] = ord("k")

    def along(start: int, metres: float):
        return near & (((station - start) % n) < metres)

    road = near & (alat <= HALF)
    surf[along(0, 2) & road] = ord("f")
    for lo, hi in design["ice"]:
        surf[along(int(lo * n), (hi - lo) * n) & road] = ord("i")
    for frac in design["boosts"]:
        surf[along(_straight_near(bend, frac, 0, 10), 7) & (alat <= 2.6)] = ord("b")
    for frac in design["ramps"]:
        s = _straight_near(bend, frac, 25, 30)
        surf[along(s, 3) & (alat <= HALF + KERB)] = ord("j")
        surf[along(s + 5, 8)] = ord("w")                 # a creek to jump over
    buf = np.empty(MAP * MAP, np.uint8)
    buf[MAP_ORDER.ravel()] = surf.ravel()
    track = Unit.from_chars(buf.tobytes().decode("ascii"))
    line_unit = Unit.from_values([int(round(v * 100)) for v in line.ravel()])

    objects = []                                        # (kind, x, y, yaw, scale)
    kinds = theme["scenery"]
    tries = 0
    while len(objects) < 170 and tries < 6000:
        tries += 1
        x, y = rng.uniform(8, MAP - 8), rng.uniform(8, MAP - 8)
        tx, ty = int(x), int(y)
        if near[ty, tx] or surf[ty, tx] == ord("w"):
            continue
        kind = kinds[rng.integers(len(kinds))]
        objects.append((kind, x, y, rng.uniform(0, TAU), rng.uniform(0.8, 1.35)))
    curve = _curvature(tangent)
    corner = np.abs(curve) > 1 / 55
    for i in range(0, n, 5):                            # tyre walls outside the corners
        if corner[i]:
            out = -np.sign(curve[i])
            normal = np.array([-tangent[i][1], tangent[i][0]])
            p = line[i] + normal * out * (HALF + KERB + 1.0)
            objects.append(("tyres", p[0], p[1], 0.0, 1.0))
    for i in range(n):                                  # a sign where each corner starts
        if corner[i] and not corner[i - 1]:
            j = (i - 25) % n
            out = -np.sign(curve[i])
            normal = np.array([-tangent[j][1], tangent[j][0]])
            p = line[j] + normal * out * (HALF + KERB + 4.0)
            yaw = math.atan2(tangent[j][1], tangent[j][0])
            objects.append(("sign_l" if curve[i] > 0 else "sign_r", p[0], p[1], yaw, 1.0))
    yaw0 = math.atan2(tangent[0][1], tangent[0][0])
    objects.append(("gate", line[0][0], line[0][1], yaw0, 1.0))
    scenery = Unit.from_values([v for kind, x, y, yaw, s in objects
                                for v in (SCENERY_KINDS.index(kind), int(round(x * 100)), int(round(y * 100)),
                                          int(round(yaw % TAU / TAU * 3125)) % 3125, int(round(s * 100)))])
    return track, line_unit, scenery


@functools.lru_cache(maxsize=4)
def world(index: int) -> World:
    return World(index, *track_process(index))


# ---------------------------------------------------------------------------
# State Units
# ---------------------------------------------------------------------------

ANGLE = ("fixed", 5, TAU / 3125, 0.0)
METRES = ("fixed", 7, 0.01, 0.0)
KART = Layout(
    x=METRES, y=METRES, z=("fixed", 5, 0.005, -3.0), vz=("fixed", 5, 0.01, -15.0),
    heading=ANGLE, speed=("fixed", 5, 0.02, -15.0), slide=("fixed", 4, 0.004, -1.25),
    drift="int", charge=("count", 3), boost=("count", 3), spin=("count", 3), fall=("count", 3),
    station=("count", 5), run=("count", 7), item="int", roulette=("count", 2), finish=("count", 7),
    hop_held="bool", item_held="bool", power="unorm", lane=("signed", 1.0), bump=("count", 2),
    wrong=("count", 2), landed=("count", 2),
    steer=("signed", 1.0),                       # the wheel: eases towards the keys, left positive
)
CONTROLS = Layout(accel="bool", brake="bool", left="bool", right="bool", drift="bool", item="bool")
ITEM_SLOTS = 8
ORB, SLICK = 1, 2
ITEMS = Layout(**{f"{name}{i}": kind for i in range(ITEM_SLOTS) for name, kind in (
    ("kind", "int"), ("x", METRES), ("y", METRES), ("lat", ("fixed", 5, 0.01, -15.0)),
    ("station", ("fixed", 7, 0.1, 0.0)), ("ttl", ("count", 4)), ("owner", "int"))})
BOX_SLOTS = 12
BOXES = Layout(**{f"b{i}": ("count", 3) for i in range(BOX_SLOTS)})    # frames until it is back
RACE = Layout(phase="int", countdown=("count", 3), clock=("count", 7), track="int", klass="int",
              **{f"p{i}": "int" for i in range(KARTS)}, banner=("count", 3), banner_kind="int",
              rocket="int", done=("count", 7))
CAMERA = Layout(x=METRES, y=METRES, z=("fixed", 5, 0.005, -3.0), yaw=ANGLE, pitch=("fixed", 3, 0.005, -0.6),
                view="int")
NONE_ITEM, TURBO, ORB_ITEM, SLICK_ITEM = 0, 1, 2, 3
ITEM_NAMES = {TURBO: "TURBO", ORB_ITEM: "ORB", SLICK_ITEM: "SLICK"}
COUNTDOWN, RACING, FINISHED, RESULTS = range(4)
FINAL_LAP, FINISH_BANNER = 1, 2
VIEWS = ("chase", "cockpit", "high")

TURN = 2.2                     # rad/s at full lock, at low speed
GRIP_FADE = 0.52               # how much of that the grip loses at top speed (a drift loses none)
STEER_IN, STEER_OUT = 0.2, 0.34  # how far the wheel turns towards the keys, and back, a frame
ACCEL, BRAKE, REVERSE = 9.0, 18.0, 6.0
HOP, RAMP_JUMP = 3.4, 7.5
BOOST_FACTOR = 1.32
CHARGE_BLUE, CHARGE_ORANGE = 20, 44    # drift charge (about frames) for a short and a long mini-turbo
SPIN_FRAMES, FALL_FRAMES = 30, 40
ORB_SPEED = 42.0


def wrap(a: float) -> float:
    return (a + math.pi) % TAU - math.pi


def kart_goal(w: World) -> int:
    return (LAPS + 1) * w.n


def lap_of(run: int, w: World) -> int:
    return max(1, min(LAPS, run // w.n))


def grid_karts(w: World, klass: str, rng: random.Random) -> list:
    """Six karts on the grid, two abreast behind the line; you start at the back."""
    karts = []
    strength = {"easy": (0.45, 0.75), "normal": (0.7, 0.93), "fast": (0.86, 1.0)}[klass]
    order = list(range(1, KARTS)) + [0]
    for slot, who in enumerate(order):
        back = 8 + slot * 6
        lat = 3.0 if slot % 2 == 0 else -3.0
        x, y, ang = w.point(w.n - back, lat)
        power = 0.9 if who == 0 else rng.uniform(*strength)
        karts.append((who, KART.new(x=x, y=y, z=0.0, heading=ang % TAU, station=w.n - back,
                                    run=w.n - back, power=power, lane=rng.uniform(-0.6, 0.6))))
    karts.sort()
    return [k for _, k in karts]


# ---------------------------------------------------------------------------
# Processes: input, drivers, karts
# ---------------------------------------------------------------------------

def input_process(held: set) -> Unit:
    return CONTROLS.new(**{name: name in held for name in CONTROLS.fields})


def driver_process(kart: Unit, w: World, karts: list, race: Unit, index: int) -> Unit:
    """A computer driver: aims at a point ahead on its own lane, eases off for sharp corners,
    drifts through long ones and uses its item when it helps."""
    k = KART.read(kart)
    r = RACE.read(race)
    if r["phase"] == COUNTDOWN:
        return CONTROLS.new(accel=r["countdown"] < 8 and k["power"] > 0.8)
    sp = max(8.0, k["speed"])
    look = int(9 + sp * 0.85)
    lane = k["lane"] * 3.6 + 1.2 * math.sin(r["clock"] / 90 + index)
    tx, ty, _ = w.point(k["station"] + look, lane)
    err = wrap(math.atan2(ty - k["y"], tx - k["x"]) - (k["heading"] + k["slide"] * 0.5))
    t0 = w.tangent[k["station"] % w.n]
    t1 = w.tangent[(k["station"] + int(look * 1.8)) % w.n]
    turn = wrap(math.atan2(t1[1], t1[0]) - math.atan2(t0[1], t0[0]))     # the bend ahead, left positive
    bend = abs(turn)
    vmax = CLASSES[KLASS_OF[r["klass"]]]
    c = dict(accel=True, brake=bend > 2.2 and k["speed"] > 0.8 * vmax, left=err > 0.05, right=err < -0.05)
    # Drift into a corner tighter than the grip takes at speed, steering into it; hold the drift
    # until the bend unwinds (or the kart points the wrong way out of it).
    way = 1 if turn > 0 else -1
    if k["drift"]:
        d = 1 if k["drift"] == 1 else -1
        c["drift"] = (bend > 0.3 and way == d) or err * d > 0.12
    else:
        c["drift"] = bend > 1.1 and k["speed"] > 13 and err * way > 0.02
    if k["item"] and not k["roulette"]:
        me = k["run"]
        others = [KART.get(o, "run") for j, o in enumerate(karts) if j != index]
        ahead = any(5 < o - me < 70 for o in others)
        behind = any(3 < me - o < 25 for o in others)
        wants = {TURBO: bend < 0.25, ORB_ITEM: ahead, SLICK_ITEM: behind}[k["item"]]
        c["item"] = wants and (r["clock"] + index * 7) % 23 == 0
    return CONTROLS.new(**c)


KLASS_OF = list(CLASSES)


def kart_process(kart: Unit, controls: Unit, w: World, race: Unit, catch_up: float = 0.0) -> Unit:
    """One frame of a kart: throttle, steering, the hop and the drift with its mini-turbo, boosts,
    ramps and air time, falling into water, and its progress along the centre line."""
    k = KART.read(kart)
    c = CONTROLS.read(controls)
    r = RACE.read(race)
    out = {"hop_held": c["drift"], "bump": max(0, k["bump"] - 1), "landed": max(0, k["landed"] - 1)}
    if r["phase"] == COUNTDOWN:
        return KART.set(kart, **out)
    x, y, z, vz = k["x"], k["y"], k["z"], k["vz"]
    heading, v, slide = k["heading"], k["speed"], k["slide"]
    drift, charge, boost, spin = k["drift"], k["charge"], k["boost"], k["spin"]
    if k["fall"]:                                      # sinking, then put back on the line
        fall = k["fall"] - 1
        if fall:
            return KART.set(kart, fall=fall, z=max(-1.6, z - 0.06), speed=0.0, **out)
        station = w.dry_station(k["station"])
        px, py, ang = w.point(station)
        run = k["run"] + (station - k["station"]) % w.n
        return KART.set(kart, x=px, y=py, z=0.0, vz=0.0, heading=ang % TAU, speed=0.0, slide=0.0,
                        drift=0, charge=0, fall=0, spin=0, boost=0, station=station, run=run, **out)
    vclass = CLASSES[KLASS_OF[r["klass"]]]
    grounded = z <= 1e-3 and vz <= 0
    surf = w.surface_at(x, y)
    grip, top = SURFACES.get(surf, (0.8, 0.6)) if grounded else (0.3, 1.0)
    vmax = vclass * (0.9 + 0.1 * k["power"] + catch_up) * top
    if boost:
        boost -= 1
        vmax = vclass * BOOST_FACTOR * max(top, 0.8)
    if spin:
        spin -= 1
        c = dict.fromkeys(c, False)
        heading += TAU * 2 / SPIN_FRAMES
        v *= 0.92
        drift, charge = 0, 0
    if c["accel"]:
        if v < vmax:
            v = min(vmax, v + (ACCEL * (1.0 - 0.55 * max(0.0, v) / vmax) + (16 if boost else 0)) * DT)
    if v > vmax:
        v = max(vmax, v - 11 * DT)
    if c["brake"]:
        v = v - BRAKE * DT if v > 0.5 else max(-REVERSE, v - 5 * DT)
    if not c["accel"] and not c["brake"]:
        v -= math.copysign(min(abs(v), 3.0 * DT), v)
    want = (1 if c["left"] else 0) - (1 if c["right"] else 0)        # +1 turns left
    # The wheel turns to full lock in about a sixth of a second and back faster, so a tap is a
    # small correction and a hold a full turn.
    rate = STEER_IN if want and want * k["steer"] >= 0 else STEER_OUT
    steer = k["steer"] + max(-rate, min(rate, want - k["steer"]))
    out["steer"] = steer
    sp = abs(v)
    # Gripping, the kart turns less the faster it goes: at top speed about a 17 m circle. Drifting,
    # it keeps its full turn: into the drift about an 11 m circle, so tight corners want a drift.
    low = min(1.0, sp / 6.0)
    authority = low * (1.12 - GRIP_FADE * min(1.0, sp / vclass))
    hop = c["drift"] and not k["hop_held"]
    if hop and grounded and sp > 4:
        vz, z, grounded = HOP, 0.002, False
    # Hold the hop key and steer, in either order: the drift starts as soon as both are held.
    if not drift and c["drift"] and want and sp > 9:
        drift, charge = (1 if want > 0 else 2), 0
    if drift and (not c["drift"] or sp < 6):           # let go: a mini-turbo if charged
        if charge >= CHARGE_ORANGE:
            boost, v = max(boost, 32), v + 3.0
        elif charge >= CHARGE_BLUE:
            boost, v = max(boost, 16), v + 1.5
        drift, charge = 0, 0
    if drift:
        d = 1 if drift == 1 else -1
        into = steer * d
        yaw = d * TURN * (0.55 + 0.4 * into) * low
        target = -d * 0.32
        if grounded:
            charge = min(124, charge + (2 if into > 0 else 1))
    else:
        yaw = steer * TURN * authority
        target = -yaw * 0.22 * (1 - grip)               # ice: the kart slides out
    if v < 0:
        yaw = -yaw
    if not grounded:
        yaw *= 0.45
    heading = (heading + yaw * DT) % TAU
    slide += (target - slide) * min(1.0, 8.0 * grip * DT)
    if not grounded or vz > 0:
        vz -= GRAVITY * DT
        z += vz * DT
        if z <= 0:
            out["landed"] = 6 if vz < -4 else out["landed"]
            z, vz = 0.0, 0.0
    ang = heading + slide
    x = min(MAP - 3.0, max(3.0, x + math.cos(ang) * v * DT))
    y = min(MAP - 3.0, max(3.0, y + math.sin(ang) * v * DT))
    fall = 0
    if z <= 0:
        s = w.surface_at(x, y)
        if s == "b":
            boost = max(boost, 26)
        elif s == "j" and v > 5:                        # a launch ramp: enough speed to clear the creek
            v = max(v, 0.85 * vclass)
            vz, z = RAMP_JUMP + 0.12 * v, 0.01
        elif s == "w":
            fall, v, drift, charge = FALL_FRAMES, 0.0, 0, 0
    station = w.nearest(x, y, k["station"])
    delta = (station - k["station"] + w.n // 2) % w.n - w.n // 2
    run = max(0, k["run"] + delta)
    wrong = min(24, k["wrong"] + 1) if delta < 0 and v > 3 else max(0, k["wrong"] - 2)
    return KART.set(kart, x=x, y=y, z=z, vz=vz, heading=heading, speed=v, slide=slide, drift=drift,
                    charge=charge, boost=boost, spin=spin, fall=fall, station=station, run=run,
                    wrong=wrong, **out)


# ---------------------------------------------------------------------------
# Processes: items, contact, race, camera
# ---------------------------------------------------------------------------

def choose_item(place: int, rng: random.Random) -> int:
    """Leaders get defence, the back of the field gets speed."""
    share = (place - 1) / (KARTS - 1)
    weights = {TURBO: 0.15 + 0.7 * share, ORB_ITEM: 0.35, SLICK_ITEM: 0.5 - 0.4 * share}
    return rng.choices(list(weights), list(weights.values()))[0]


def items_process(items: Unit, boxes: Unit, karts: list, controls: list, w: World, race: Unit,
                  rng: random.Random) -> tuple:
    """Item boxes give a roulette and then an item; items are used on the key's press; orbs run
    along the track to the next kart, slicks wait on the ground; a hit spins a kart round."""
    iv, bv = ITEMS.read(items), BOXES.read(boxes)
    r = RACE.read(race)
    kv = [KART.read(k) for k in karts]
    cv = [CONTROLS.read(c) for c in controls]
    places = {r[f"p{p}"]: p + 1 for p in range(KARTS)}
    change = [dict() for _ in karts]
    for b in range(min(BOX_SLOTS, len(w.boxes))):
        if bv[f"b{b}"]:
            bv[f"b{b}"] -= 1
    for i, k in enumerate(kv):
        if k["fall"] or k["z"] > 1.6:
            continue
        for b, (bx, by) in enumerate(w.boxes[:BOX_SLOTS]):
            if not bv[f"b{b}"] and (k["x"] - bx) ** 2 + (k["y"] - by) ** 2 < 1.9 ** 2:
                bv[f"b{b}"] = 90
                if not k["item"] and not k["roulette"]:
                    change[i]["roulette"] = 30
    free = [s for s in range(ITEM_SLOTS) if not iv[f"kind{s}"]]

    def spawn(kind, x, y, lat, station, ttl, owner):
        if free:
            s = free.pop(0)
            iv.update({f"kind{s}": kind, f"x{s}": x, f"y{s}": y, f"lat{s}": lat, f"station{s}": station,
                       f"ttl{s}": ttl, f"owner{s}": owner})

    for i, k in enumerate(kv):
        roulette = change[i].get("roulette", k["roulette"])
        if k["roulette"] and roulette == k["roulette"]:
            change[i]["roulette"] = roulette - 1
            if roulette == 1:
                change[i]["item"] = choose_item(places.get(i, KARTS), rng)
        use = cv[i]["item"] and not k["item_held"]
        change[i]["item_held"] = cv[i]["item"]
        if use and k["item"] and not k["spin"] and not k["fall"]:
            change[i]["item"] = NONE_ITEM
            fx, fy = math.cos(k["heading"]), math.sin(k["heading"])
            if k["item"] == TURBO:
                change[i]["boost"] = 36
                change[i]["speed"] = k["speed"] + 4
            elif k["item"] == ORB_ITEM:
                t = w.tangent[k["station"] % w.n]
                lx, ly = w.line[k["station"] % w.n]
                lat = -t[1] * (k["x"] - lx) + t[0] * (k["y"] - ly)
                spawn(ORB, k["x"] + fx * 2.5, k["y"] + fy * 2.5, lat, (k["station"] + 3) % w.n, 150, i)
            elif k["item"] == SLICK_ITEM:
                spawn(SLICK, k["x"] - fx * 2.6, k["y"] - fy * 2.6, 0.0, k["station"], 600, i)

    def hit(j):
        change[j].update(spin=SPIN_FRAMES, drift=0, charge=0)

    for s in range(ITEM_SLOTS):
        kind = iv[f"kind{s}"]
        if not kind:
            continue
        ttl = iv[f"ttl{s}"] - 1
        if kind == ORB:
            st = (iv[f"station{s}"] + ORB_SPEED * DT) % w.n
            lat = iv[f"lat{s}"] * 0.95
            x, y, _ = w.point(st, lat)
            iv.update({f"station{s}": st, f"lat{s}": lat, f"x{s}": x, f"y{s}": y})
        x, y = iv[f"x{s}"], iv[f"y{s}"]
        for j, k in enumerate(kv):
            if j == iv[f"owner{s}"] and (kind == ORB or ttl > 585):
                continue
            reach = 1.5 if kind == ORB else 1.3
            if k["z"] < 1.4 and not k["fall"] and (k["x"] - x) ** 2 + (k["y"] - y) ** 2 < reach ** 2:
                hit(j)
                ttl = 0
                break
        iv[f"ttl{s}"] = max(0, ttl)
        if ttl <= 0:
            iv[f"kind{s}"] = 0
    karts = [KART.set(k, **ch) if ch else k for k, ch in zip(karts, change)]
    return ITEMS.set(items, **iv), BOXES.set(boxes, **bv), karts


def contact_process(karts: list, w: World) -> list:
    """Karts closer than a kart's width push apart; trees, rocks and tyre walls stop a kart (a
    fast crash spins it)."""
    kv = [KART.read(k) for k in karts]
    moved = [dict(x=k["x"], y=k["y"]) for k in kv]
    extra = [dict() for _ in kv]
    for i in range(len(kv)):
        for j in range(i + 1, len(kv)):
            dx, dy = moved[j]["x"] - moved[i]["x"], moved[j]["y"] - moved[i]["y"]
            d = math.hypot(dx, dy)
            if d < 1.9 and abs(kv[i]["z"] - kv[j]["z"]) < 1.0 and not (kv[i]["fall"] or kv[j]["fall"]):
                push = (1.9 - d) / 2
                ux, uy = (dx / d, dy / d) if d > 1e-6 else (1.0, 0.0)
                moved[i]["x"] -= ux * push
                moved[i]["y"] -= uy * push
                moved[j]["x"] += ux * push
                moved[j]["y"] += uy * push
                for a in (i, j):
                    extra[a]["bump"] = 6
                    extra[a]["speed"] = kv[a]["speed"] * 0.97
    if len(w.solid):
        for i, k in enumerate(kv):
            if k["z"] > 1.5:
                continue
            d = np.hypot(w.solid[:, 0] - moved[i]["x"], w.solid[:, 1] - moved[i]["y"])
            reach = w.solid[:, 2] + 0.9
            hits = np.nonzero(d < reach)[0]
            for h in hits[:2]:
                dx, dy = moved[i]["x"] - w.solid[h, 0], moved[i]["y"] - w.solid[h, 1]
                dd = max(1e-6, math.hypot(dx, dy))
                moved[i]["x"] = w.solid[h, 0] + dx / dd * reach[h]
                moved[i]["y"] = w.solid[h, 1] + dy / dd * reach[h]
                extra[i]["speed"] = k["speed"] * 0.35
                extra[i]["bump"] = 8
                if k["speed"] > 14 and not k["spin"]:
                    extra[i]["spin"] = 20
    out = []
    for k, unit, m, e in zip(kv, karts, moved, extra):
        if (m["x"], m["y"]) != (k["x"], k["y"]):
            e.update(m)
        out.append(KART.set(unit, **e) if e else unit)
    return out


def race_process(race: Unit, before: list, karts: list, w: World, held: set) -> tuple:
    """The countdown (with a rocket start for an accelerator pressed just before GO), the clock,
    finishing, places, and the banners (final lap, finish)."""
    r = RACE.read(race)
    phase, countdown, clock = r["phase"], r["countdown"], r["clock"]
    out = {"banner": max(0, r["banner"] - 1)}
    if phase == COUNTDOWN:
        countdown -= 1
        if "accel" in held:
            out["rocket"] = 1 if countdown < 16 and r["rocket"] != 2 else 2
        if countdown <= 0:
            phase = RACING
            if out.get("rocket", r["rocket"]) == 1:
                karts[0] = KART.set(karts[0], boost=24, speed=8.0)
    else:
        clock += 1
    goal = kart_goal(w)
    kv = [KART.read(k) for k in karts]
    for i, k in enumerate(kv):
        if not k["finish"] and k["run"] >= goal and phase != COUNTDOWN:
            karts[i] = KART.set(karts[i], finish=clock)
            k["finish"] = clock
    order = sorted(range(KARTS), key=lambda i: (0, kv[i]["finish"]) if kv[i]["finish"] else (1, -kv[i]["run"]))
    out.update({f"p{p}": i for p, i in enumerate(order)})
    was, now = KART.get(before[0], "run"), kv[0]["run"]
    if now // w.n == LAPS and was // w.n == LAPS - 1:
        out.update(banner=60, banner_kind=FINAL_LAP)
    if kv[0]["finish"] and phase == RACING:
        phase = FINISHED
        out.update(banner=90, banner_kind=FINISH_BANNER, done=clock)
    if phase == FINISHED and (all(k["finish"] for k in kv) or clock - out.get("done", r["done"]) > 12 * FPS):
        phase = RESULTS
    out.update(phase=phase, countdown=max(0, countdown), clock=clock)
    return RACE.set(race, **out), karts


def camera_process(camera: Unit, kart: Unit) -> Unit:
    """Behind the kart (lagging a little, so drifts show), in the driver's seat, or high behind.
    A spinning kart does not spin the camera."""
    cam = CAMERA.read(camera)
    k = KART.read(kart)
    view = cam["view"]
    target = k["heading"] + k["slide"] * 0.55
    if k["spin"]:
        target = cam["yaw"]
    ease = 0.5 if view == 1 else 0.22
    yaw = (cam["yaw"] + wrap(target - cam["yaw"]) * ease) % TAU
    dist, height, pitch = {0: (4.4, 1.85, -0.13), 1: (0.05, 0.98, -0.14), 2: (9.5, 5.2, -0.36)}[view]
    zk = max(0.0, k["z"]) * 0.85 + min(0.0, k["z"])
    bob = 0.03 * math.sin(k["station"] * 1.7) if k["bump"] else 0.0
    return CAMERA.set(camera, x=k["x"] - math.cos(yaw) * dist, y=k["y"] - math.sin(yaw) * dist,
                      z=zk + height + bob, yaw=yaw, pitch=pitch)


# ---------------------------------------------------------------------------
# Process: render. Every cell casts a ray from the camera: sky, ground plane, models.
# ---------------------------------------------------------------------------

RAMP = " .:-=+*#%@"
SOLID_RAMP = ":-=+*#%@"
FOV = math.radians(74)
COVER = np.full(256, 0.45, np.float32)                 # how much of a cell each character inks
for _ch, _c in {" ": 0, ".": 0.1, ",": 0.12, "'": 0.1, '"': 0.18, ":": 0.18, "-": 0.18, "~": 0.25,
                "=": 0.3, "+": 0.3, "^": 0.25, "<": 0.32, ">": 0.32, "/": 0.25, "|": 0.28, "*": 0.38,
                "o": 0.4, "?": 0.42, "#": 0.62, "%": 0.55, "@": 0.72, "_": 0.15}.items():
    COVER[ord(_ch)] = _c


def _hash(a: np.ndarray, b: np.ndarray, salt: int = 0) -> np.ndarray:
    """A repeatable pseudo-random 0..1 per integer lattice point."""
    h = (a.astype(np.int64) * 73856093) ^ (b.astype(np.int64) * 19349663) ^ (salt * 83492791)
    h = (h ^ (h >> 13)) * 1274126177
    return ((h ^ (h >> 16)) & 0xFFFF) / 65535.0


def _noise(x: np.ndarray, y: np.ndarray, salt: int = 0) -> np.ndarray:
    """Smooth value noise, 0..1."""
    xi, yi = np.floor(x), np.floor(y)
    fx, fy = x - xi, y - yi
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    a, b = _hash(xi, yi, salt), _hash(xi + 1, yi, salt)
    c, d = _hash(xi, yi + 1, salt), _hash(xi + 1, yi + 1, salt)
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


class Frame:
    """One frame being drawn: per cell a character, a foreground and a background colour, an
    opacity (for unipixels) and the depth of what is there."""

    def __init__(self, cols: int, rows: int, aspect: float):
        self.cols, self.rows, self.aspect = cols, rows, aspect
        self.glyph = np.full((rows, cols), 32, np.uint8)
        self.fg = np.zeros((rows, cols, 3), np.float32)
        self.bg = np.zeros((rows, cols, 3), np.float32)
        self.alpha = np.ones((rows, cols), np.float32)
        self.depth = np.full((rows, cols), np.inf, np.float32)


class View:
    """The camera for one frame: its position and axes, the focal lengths in cells, and the
    unit direction of every cell's ray."""

    def __init__(self, cam: dict, cols: int, rows: int, aspect: float):
        yaw, pitch = cam["yaw"], cam["pitch"]
        self.C = np.array([cam["x"], cam["y"], cam["z"]])
        self.f = np.array([math.cos(yaw) * math.cos(pitch), math.sin(yaw) * math.cos(pitch), math.sin(pitch)])
        self.r = np.array([math.sin(yaw), -math.cos(yaw), 0.0])
        self.u = np.cross(self.r, self.f)
        self.fx = (cols / 2) / math.tan(FOV / 2)
        self.fy = self.fx * aspect
        self.cols, self.rows = cols, rows
        sx, sy = _screen_grid(cols, rows, aspect)
        d = self.f[None, None, :] + sx[..., None] * self.r[None, None, :] - sy[..., None] * self.u[None, None, :]
        self.D = (d / np.linalg.norm(d, axis=-1, keepdims=True)).astype(np.float32)

    def project(self, p) -> tuple:
        """(column, row, depth) of a world point."""
        v = np.asarray(p) - self.C
        z = float(v @ self.f)
        if z <= 0.05:
            return None
        return self.cols / 2 + self.fx * float(v @ self.r) / z, self.rows / 2 - self.fy * float(v @ self.u) / z, z


@functools.lru_cache(maxsize=8)
def _screen_grid(cols: int, rows: int, aspect: float):
    fx = (cols / 2) / math.tan(FOV / 2)
    fy = fx * aspect
    c = (np.arange(cols) + 0.5 - cols / 2) / fx
    r = (np.arange(rows) + 0.5 - rows / 2) / fy
    return np.meshgrid(c, r)


def _mix(a, b, t):
    return a + (b - a) * t


def _sun(theme) -> np.ndarray:
    az, el = theme["sun"]
    return np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])


def _shade_sky(D: np.ndarray, w: World):
    """Background, foreground and character of the sky in directions D (unit vectors): the
    gradient, the sun, stars or clouds, and the mountains along the horizon."""
    th = w.theme
    e = np.arcsin(np.clip(D[..., 2], -1, 1))
    a = np.arctan2(D[..., 1], D[..., 0])
    top, low = np.array(th["sky"][0], np.float32), np.array(th["sky"][1], np.float32)
    k = np.clip(e / 0.5, 0, 1) ** 0.6
    col = _mix(low, top, k[..., None])
    glyph = np.full(e.shape, 32, np.uint8)
    fg = col * 1.08
    sun = _sun(th)
    ang = np.arccos(np.clip(D @ sun.astype(np.float32), -1, 1))
    glow = np.clip(1 - ang / 0.12, 0, 1)[..., None]
    col = _mix(col, np.array([255, 236, 180], np.float32), glow * 0.7)
    disc = ang < 0.04
    glyph[disc] = ord("@")
    fg[disc] = (255, 252, 225)
    if th["stars"]:
        h = _hash(np.floor(a * 160), np.floor(e * 160), 3)
        star = (h < 0.012) & (e > 0.04) & ~disc
        glyph[star] = np.where(h[star] < 0.004, ord("*"), ord("."))
        fg[star] = (240, 240, 255)
    if th["clouds"]:
        n = _noise(a * 5, e * 16, 7) * _noise(a * 11, e * 30, 9) ** 0.3
        band = np.clip(1 - np.abs(e - 0.17) / 0.14, 0, 1)
        cloud = n * band
        cmask = cloud > 0.42
        cc = np.clip((cloud - 0.42) * 4, 0, 1)[..., None]
        col = np.where(cmask[..., None], _mix(col, np.array([246, 246, 252], np.float32), 0.35 + 0.6 * cc), col)
        edge = cmask & (cloud < 0.5)
        glyph[edge & ~disc] = ord("~")
        fg[edge] = (255, 255, 255)
    seed = w.design["seed"]                               # mountains, at the horizon
    prof = (0.05 + 0.028 * np.sin(3 * a + seed) + 0.017 * np.sin(7 * a + seed * 2)
            + 0.009 * np.sin(13 * a + seed * 3) + 0.004 * np.sin(29 * a))
    if w.design["theme"] == "dunes":
        prof = np.where(prof > 0.062, 0.07, prof * 0.55)            # mesas: flat tops
    slope = np.cos(3 * a + seed) * 3 + np.cos(7 * a + seed * 2) * 2
    mount = e < prof
    mc = np.array(th["mountains"], np.float32) * np.where(slope > 0, 1.05, 0.82)[..., None]
    if th["caps"]:
        cap = (e > prof - 0.012) & (prof > 0.06)
        mc = np.where(cap[..., None], np.array([238, 242, 250], np.float32), mc)
    haze = np.array(th["haze"], np.float32)
    mc = _mix(mc, haze, np.clip(1 - e / np.maximum(prof, 1e-3), 0, 1)[..., None] * 0.45)
    col = np.where(mount[..., None], mc, col)
    ridge = mount & (prof - e < 0.005)
    glyph[mount] = 32
    glyph[ridge] = ord("^")
    fg = np.where(mount[..., None], mc * 1.25, fg)
    return col, np.clip(fg, 0, 255), glyph


SKY_AZ, SKY_EL, SKY_LOW, SKY_HIGH = 1024, 320, -0.12, 1.45     # the baked panorama: size and reach


def sky_bake(w: World) -> tuple:
    """The whole sky around the circuit, computed once: a panorama of azimuth x elevation."""
    if getattr(w, "_sky", None) is None:
        a = (np.arange(SKY_AZ) + 0.5) / SKY_AZ * TAU - math.pi
        e = SKY_LOW + (np.arange(SKY_EL) + 0.5) / SKY_EL * (SKY_HIGH - SKY_LOW)
        ee, aa = np.meshgrid(e, a, indexing="ij")
        D = np.stack([np.cos(ee) * np.cos(aa), np.cos(ee) * np.sin(aa), np.sin(ee)], axis=-1).astype(np.float32)
        col, fg, glyph = _shade_sky(D, w)
        w._sky = (np.clip(col, 0, 255).astype(np.uint8), fg.astype(np.uint8), glyph)
    return w._sky


def draw_sky(fr: Frame, view: View, w: World, clock: int):
    """The sky, looked up in the circuit's panorama, in the rows that can show it: the rows above
    the ground's far edge (the camera does not roll, so that is a row)."""
    edge = view.D[:, 0, 2]
    reach = edge > -view.C[2] / (FAR * 1.25) - 0.01
    sky_rows = int(np.nonzero(reach)[0].max()) + 1 if reach.any() else 0
    if sky_rows == 0:
        return
    D = view.D[:sky_rows]
    col, fg, glyph = sky_bake(w)
    ai = ((np.arctan2(D[..., 1], D[..., 0]) + math.pi) / TAU * SKY_AZ).astype(np.int32) % SKY_AZ
    ei = np.clip(((np.arcsin(np.clip(D[..., 2], -1, 1)) - SKY_LOW) / (SKY_HIGH - SKY_LOW) * SKY_EL).astype(np.int32),
                 0, SKY_EL - 1)
    fr.bg[:sky_rows] = col[ei, ai]
    fr.fg[:sky_rows] = fg[ei, ai]
    fr.glyph[:sky_rows] = glyph[ei, ai]
    fr.alpha[:sky_rows] = 0.9


GROUND_FLAT = {"d": ((122, 92, 62), (150, 116, 82))}


def _shade_ground(code, st, lat, gx, gy, h, near, foot, theme, clock):
    """Background, foreground and character of ground points: each surface's look, its stripes,
    kerbs, chequers and dashes. `near` says where fine detail (specks of grass, sand, snow) is
    worth drawing; `foot` is how many metres one column covers there (thin dashes widen)."""
    n = len(code)
    bg = np.zeros((n, 3), np.float32)
    fg = np.zeros((n, 3), np.float32)
    glyph = np.full(n, 32, np.uint8)

    def paint(mask, b, f, g=None):
        bg[mask] = b if np.ndim(b) < 2 else b[mask]
        fg[mask] = f if np.ndim(f) < 2 else f[mask]
        if g is not None:
            glyph[mask] = g if np.ndim(g) == 0 else g[mask]

    g0, g1 = (np.array(c, np.float32) for c in theme["ground"])
    m = code == ord("g")
    if m.any():
        stripe = (np.floor((gx * 0.6 + gy * 0.8) / 6) % 2 == 0)[:, None]
        base = np.where(stripe, g0, g1)
        paint(m, base, base * 1.3, np.where((h < 0.16) & near, ord("'"), np.where((h < 0.22) & near, ord(","), 32)))
    for ch in "sn":
        m = code == ord(ch)
        if m.any():
            stripe = (np.floor((gx * 0.3 - gy * 0.95) / 3.5) % 2 == 0)[:, None]
            base = np.where(stripe, g0, g1)
            g = ord("~") if ch == "s" else ord(".")
            paint(m, base, np.minimum(base * 1.12 + 20, 255), np.where((h < 0.12) & near, g, 32))
    m = code == ord("d")
    if m.any():
        paint(m, np.array(GROUND_FLAT["d"][0], np.float32) * (0.92 + 0.16 * h[:, None]),
              GROUND_FLAT["d"][1], np.where(h < 0.2, ord("."), 32))
    road = np.array(theme["road"], np.float32)
    m = code == ord("r")
    if m.any():
        paint(m, road * (0.94 + 0.12 * h[:, None]), road * 1.5, np.where((h < 0.1) & near, ord("."), 32))
        dash = m & (np.abs(lat) < 0.16 + foot * 0.6) & (st % 12 < 5)
        paint(dash, (226, 226, 214), (255, 255, 255), 32)
    m = code == ord("k")
    if m.any():
        red = ((st // 3) % 2 == 0)[:, None]
        paint(m, np.where(red, np.float32([205, 40, 40]), np.float32([232, 232, 232])),
              np.where(red, np.float32([150, 20, 20]), np.float32([190, 190, 190])),
              np.where(near, ord("="), 32))
    m = code == ord("f")
    if m.any():
        white = ((np.floor(lat / 1.4) + st) % 2 == 0)[:, None]
        paint(m, np.where(white, np.float32([240, 240, 240]), np.float32([20, 20, 24])), (120, 120, 120), 32)
    m = code == ord("b")
    if m.any():
        lit = ((st + clock // 2) % 4 == 0)[:, None]
        paint(m, np.where(lit, np.float32([255, 236, 110]), np.float32([240, 186, 30])), (255, 250, 210), ord("^"))
    m = code == ord("j")
    if m.any():
        white = (np.floor(lat / 1.2) % 2 == 0)[:, None]
        paint(m, np.where(white, np.float32([240, 230, 210]), np.float32([226, 120, 40])), (120, 60, 20), ord("/"))
    m = code == ord("i")
    if m.any():
        paint(m, np.float32([176, 218, 238]) * (0.95 + 0.1 * h[:, None]), (250, 255, 255),
              np.where((h < 0.28) & near, ord("-"), 32))
    m = code == ord("w")
    if m.any():
        wave = (h + 0.25 * np.sin(gx * 0.45 + gy * 0.2 + clock * 0.15)) % 1
        paint(m, (36, 96, 178), (140, 200, 248), np.where(wave < 0.3, ord("~"), 32))
    return bg, fg, glyph


BAKE = 2                                   # baked ground texels per metre
ANIMATED = np.array([ord("b"), ord("w")])  # surfaces shaded every frame (they move)
DETAIL = np.array([ord(c) for c in "',~.=-"])   # specks drawn only near the camera


def ground_bake(w: World) -> tuple:
    """The ground's look, computed once per circuit at half a metre: background and foreground
    colours, the character drawn near the camera and the one drawn farther away."""
    if getattr(w, "_bake", None) is None:
        size = MAP * BAKE
        bg = np.empty((size, size, 3), np.uint8)
        fg = np.empty((size, size, 3), np.uint8)
        near_g = np.empty((size, size), np.uint8)
        far_g = np.empty((size, size), np.uint8)
        xs = (np.arange(size) + 0.5) / BAKE
        for y0 in range(0, size, 125):
            ys = (np.arange(y0, min(size, y0 + 125)) + 0.5) / BAKE
            gx, gy = np.meshgrid(xs, ys)
            gx, gy = gx.ravel(), gy.ravel()
            tx, ty = gx.astype(np.int32), gy.astype(np.int32)
            code, st, lat = w.surface[ty, tx], w.station[ty, tx], w.lateral[ty, tx]
            h = _hash(np.floor(gx * 3), np.floor(gy * 3), 1)
            b, f, g_near = _shade_ground(code, st, lat, gx, gy, h, True, 0.25, w.theme, 0)
            g_far = np.where(np.isin(g_near, DETAIL) & (code != ord("d")), 32, g_near)   # no specks far off
            rows = slice(y0, y0 + len(ys))
            bg[rows] = np.clip(b, 0, 255).reshape(len(ys), size, 3)
            fg[rows] = np.clip(f, 0, 255).reshape(len(ys), size, 3)
            near_g[rows] = g_near.reshape(len(ys), size)
            far_g[rows] = g_far.reshape(len(ys), size)
        w._bake = (bg, fg, near_g, far_g)
    return w._bake


def draw_ground(fr: Frame, view: View, w: World, clock: int, karts: list, items: dict):
    """Every ray that meets the ground plane: the baked look where it lands on the map; boost
    pads, water and the land beyond the map shaded as it is now; shadows, slicks and haze."""
    D, C = view.D, view.C
    rows, cols = np.nonzero(D[..., 2] < -1e-4)
    d = D[rows, cols]
    t = -C[2] / d[:, 2]
    keep = t < FAR * 1.25
    rows, cols, d, t = rows[keep], cols[keep], d[keep], t[keep]
    gx, gy = C[0] + t * d[:, 0], C[1] + t * d[:, 1]
    th = w.theme
    near = t / view.fx < 0.45                                # one column covers under 0.45 m
    bake_bg, bake_fg, bake_near, bake_far = ground_bake(w)
    bx = np.clip((gx * BAKE).astype(np.int32), 0, MAP * BAKE - 1)
    by = np.clip((gy * BAKE).astype(np.int32), 0, MAP * BAKE - 1)
    bg = bake_bg[by, bx].astype(np.float32)
    fg = bake_fg[by, bx].astype(np.float32)
    glyph = np.where(near, bake_near[by, bx], bake_far[by, bx])
    inside = (gx >= 0) & (gx < MAP) & (gy >= 0) & (gy < MAP)
    tx, ty = np.clip(gx.astype(np.int32), 0, MAP - 1), np.clip(gy.astype(np.int32), 0, MAP - 1)
    code = np.where(inside, w.surface[ty, tx], ord(th["offroad"]))
    live = ~inside | np.isin(code, ANIMATED)
    if live.any():
        i = np.nonzero(live)[0]
        st = np.where(inside[i], w.station[ty[i], tx[i]], -1)
        lat = np.where(inside[i], w.lateral[ty[i], tx[i]], 99.0)
        h = _hash(np.floor(gx[i] * 3), np.floor(gy[i] * 3), 1)
        bg[i], fg[i], glyph[i] = _shade_ground(code[i], st, lat, gx[i], gy[i], h, near[i], t[i] / view.fx,
                                               th, clock)
    # Shadows under karts, slicks on the ground
    for x, y, z, heading in karts:
        if (x - C[0]) ** 2 + (y - C[1]) ** 2 > 90 ** 2:
            continue
        dx, dy = gx - x, gy - y
        cs, sn = math.cos(heading), math.sin(heading)
        along, across = dx * cs + dy * sn, -dx * sn + dy * cs
        grow = 1 + max(0.0, z) * 0.12
        sh = (along / (1.3 * grow)) ** 2 + (across / (0.95 * grow)) ** 2 < 1
        if sh.any():
            dark = 0.5 + min(0.3, max(0.0, z) * 0.08)
            bg[sh] *= dark
            fg[sh] *= dark
    for (x, y) in items.get("slicks", ()):
        sl = (gx - x) ** 2 + (gy - y) ** 2 < 1.15 ** 2
        if sl.any():
            bg[sl], fg[sl], glyph[sl] = (40, 30, 52), (150, 96, 190), ord("%")
    haze = np.array(th["haze"], np.float32)
    fog = (np.clip((t - 30) / (FAR - 30), 0, 1) ** 1.25)[:, None]
    bg = _mix(bg, haze, fog)
    fg = _mix(fg, haze, np.minimum(1, fog * 1.1))
    glyph[fog[:, 0] > 0.75] = 32
    fr.bg[rows, cols] = bg
    fr.fg[rows, cols] = fg
    fr.glyph[rows, cols] = glyph
    fr.depth[rows, cols] = t
    fr.alpha[rows, cols] = 1 - 0.55 * fog[:, 0]


def _rotz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class Placed:
    """A model put in the world: where, turned how far, how big; with what culling and the screen
    box need, worked out once (the scenery never moves)."""

    __slots__ = ("model", "pos", "yaw", "scale", "rot", "centre", "radius", "corners", "box_corners")

    def __init__(self, model: Model, pos, yaw: float, scale: float):
        self.model, self.pos, self.yaw, self.scale = model, np.asarray(pos, float), yaw, scale
        self.rot = _rotz(yaw)
        self.centre = self.pos + self.rot @ (model.centre * scale)
        self.radius = model.extent * scale
        self.corners = (model.corners * scale) @ self.rot.T + self.pos
        self.box_corners = (model.box_corners * scale) @ self.rot.T + self.pos      # (boxes, 8, 3)


def scenery(w: World) -> tuple:
    """The circuit's scenery placed once: the Placed objects, their centres and radii as arrays
    (for culling them all at once) and their colours."""
    if getattr(w, "_placed", None) is None:
        placed = [Placed(MODELS[kind], (x, y, 0.0), yaw, s) for kind, x, y, yaw, s in w.objects]
        w._placed = (placed, np.array([p.centre for p in placed]), np.array([p.radius for p in placed]),
                     [_static_colours(kind) for kind, *_ in w.objects])
    return w._placed


def draw_model(fr: Frame, view: View, model: Model, pos, yaw: float, scale: float, colours: np.ndarray,
               w: World, clock: int, placed: Placed | None = None):
    """Ray-cast one model (its boxes) into the frame where it is nearer than what is there."""
    if placed is None:
        placed = Placed(model, pos, yaw, scale)
    pos, rot = placed.pos, placed.rot
    centre = placed.centre
    v = centre - view.C
    z = float(v @ view.f)
    radius = placed.radius
    if z < -radius or z > FAR + radius:
        return
    cols, rows = view.cols, view.rows
    if abs(float(v @ view.r)) - radius > (z + radius) * cols / 2 / view.fx:
        return                                            # wholly left or right of the view
    # The screen box: the model's eight outer corners, projected (the whole screen if one is
    # behind the camera).
    corners = placed.corners - view.C
    cz = corners @ view.f
    if cz.min() > 0.3:
        cx = cols / 2 + view.fx * (corners @ view.r) / cz
        cy = rows / 2 - view.fy * (corners @ view.u) / cz
        c0, c1 = max(0, int(cx.min()) - 1), min(cols, int(cx.max()) + 2)
        r0, r1 = max(0, int(cy.min()) - 1), min(rows, int(cy.max()) + 2)
    else:
        c0, c1, r0, r1 = 0, cols, 0, rows
    if c0 >= c1 or r0 >= r1:
        return
    if fr.depth[r0:r1, c0:c1].max() < z - radius:
        return                                            # hidden behind what is already there
    D = view.D[r0:r1, c0:c1].reshape(-1, 3)
    inv_rot = rot.T.astype(np.float32)
    o = (rot.T @ (view.C - pos) / scale).astype(np.float32)
    d = (D @ inv_rot.T) / np.float32(scale)
    d = np.where(np.abs(d) < 1e-9, np.float32(1e-9), d)
    inv = (1.0 / d).T                                      # (3, rays): axis first, which is fast
    depth = fr.depth[r0:r1, c0:c1].reshape(-1)
    width = c1 - c0
    if (r1 - r0) * width > 700 and len(model.lo) > 1:
        hits = _cast_box_by_box(view, placed, o, inv, depth, r0, r1, c0, c1)
        if hits is None:
            return
        idx, best, t, axis = hits
        dl = d[idx]
        _shade_hits(fr, view, model, w, colours, idx, best, t, axis, dl, o, r0, c0, width, rot)
        return
    # First the model's outer box: only rays that enter it, nearer than what is there, go on.
    e1, e2 = (model.box_lo - o)[:, None] * inv, (model.box_hi - o)[:, None] * inv
    lo_t, hi_t = np.minimum(e1, e2), np.maximum(e1, e2)
    enter = np.maximum(np.maximum(lo_t[0], lo_t[1]), lo_t[2])
    leave = np.minimum(np.minimum(hi_t[0], hi_t[1]), hi_t[2])
    rays = np.nonzero((enter < leave) & (leave > 1e-3) & (enter < depth))[0]
    if not len(rays):
        return
    inv = inv[:, rays]
    t1 = (model.lo_t[:, None, :] - o[:, None, None]) * inv[:, :, None]       # (3, rays, boxes)
    t2 = (model.hi_t[:, None, :] - o[:, None, None]) * inv[:, :, None]
    tmin, tmax = np.minimum(t1, t2), np.maximum(t1, t2)
    tn = np.maximum(np.maximum(tmin[0], tmin[1]), tmin[2])
    tf = np.minimum(np.minimum(tmax[0], tmax[1]), tmax[2])
    tn = np.where((tn < tf) & (tn > 1e-3), tn, np.inf)
    best = tn.argmin(-1)
    sel = np.arange(len(best))
    t = tn[sel, best]
    hit = np.isfinite(t) & (t < depth[rays])
    if not hit.any():
        return
    sel, best, t = sel[hit], best[hit], t[hit]
    axis = tmin[:, sel, best].argmax(0)
    idx = rays[sel]
    dl = d[idx]
    _shade_hits(fr, view, model, w, colours, idx, best, t, axis, dl, o, r0, c0, c1 - c0, rot)


def _cast_box_by_box(view: View, placed: Placed, o, inv, depth, r0, r1, c0, c1):
    """For a model filling much of the screen: each box against only the rays inside its own
    projected rectangle, keeping the nearest hit per ray. (idx, box, t, axis) or None."""
    model = placed.model
    width = c1 - c0
    n = (r1 - r0) * width
    best_t = depth.astype(np.float32).copy()
    best_box = np.full(n, -1, np.int32)
    best_axis = np.zeros(n, np.int8)
    corners = placed.box_corners - view.C                                   # (boxes, 8, 3)
    cz = corners @ view.f
    cx = view.cols / 2 + view.fx * (corners @ view.r) / np.maximum(cz, 1e-3)
    cy = view.rows / 2 - view.fy * (corners @ view.u) / np.maximum(cz, 1e-3)
    lo_all, hi_all = model.lo.astype(np.float32), model.hi.astype(np.float32)
    for b in range(len(model.lo)):
        if cz[b].max() <= 0.05:
            continue                                                        # wholly behind the eye
        if cz[b].min() > 0.3:
            a0, a1 = max(r0, int(cy[b].min()) - 1), min(r1, int(cy[b].max()) + 2)
            b0, b1 = max(c0, int(cx[b].min()) - 1), min(c1, int(cx[b].max()) + 2)
        else:
            a0, a1, b0, b1 = r0, r1, c0, c1
        if a0 >= a1 or b0 >= b1:
            continue
        rr, cc = np.mgrid[a0 - r0:a1 - r0, b0 - c0:b1 - c0]
        rays = (rr * width + cc).ravel()
        iv = inv[:, rays]
        t1 = (lo_all[b][:, None] - o[:, None]) * iv
        t2 = (hi_all[b][:, None] - o[:, None]) * iv
        tmin, tmax = np.minimum(t1, t2), np.maximum(t1, t2)
        tn = np.maximum(np.maximum(tmin[0], tmin[1]), tmin[2])
        tf = np.minimum(np.minimum(tmax[0], tmax[1]), tmax[2])
        win = (tn < tf) & (tn > 1e-3) & (tn < best_t[rays])
        if win.any():
            hit = rays[win]
            best_t[hit] = tn[win]
            best_box[hit] = b
            best_axis[hit] = tmin[:, win].argmax(0)
    idx = np.nonzero(best_box >= 0)[0]
    if not len(idx):
        return None
    return idx, best_box[idx], best_t[idx], best_axis[idx].astype(np.int64)


def _shade_hits(fr: Frame, view: View, model: Model, w: World, colours, idx, best, t, axis, dl, o, r0, c0, width,
                rot):
    """Light the faces the rays hit, put the textures on them, haze them, and write them in."""
    normal = np.zeros((len(idx), 3))
    normal[np.arange(len(idx)), axis] = -np.sign(dl[np.arange(len(idx)), axis])
    nw = normal @ rot.T
    sun = _sun(w.theme)
    lum = 0.5 + 0.42 * np.clip(nw @ sun, 0, 1) + 0.14 * np.clip(nw[:, 2], 0, 1)   # sun, and sky above
    col = colours[best] * lum[:, None]
    glyph = np.array([ord(SOLID_RAMP[i]) for i in range(len(SOLID_RAMP))], np.uint8)[
        np.clip((lum * len(SOLID_RAMP)).astype(int) - 1, 0, len(SOLID_RAMP) - 1)]
    fg = np.minimum(col * 1.3 + 18, 255)
    bg = col * 0.58
    p = o + dl * t[:, None]                               # the hit point, in the model's frame
    for b, tex in enumerate(model.textures):
        if tex is None:
            continue
        on = best == b
        if not on.any():
            continue
        lo, hi = model.lo[b], model.hi[b]
        rel = (p[on] - lo) / (hi - lo)
        ax = axis[on]
        if tex == "?":
            u = np.where(ax == 0, rel[:, 1], rel[:, 0])
            vv = np.where(ax == 2, rel[:, 1], rel[:, 2])
            mark = (np.abs(u - 0.5) < 0.26) & (np.abs(vv - 0.5) < 0.32)
            g = glyph[on]
            g[mark] = ord("?")
            glyph[on] = g
            f = fg[on]
            f[mark] = (255, 255, 255)
            fg[on] = f
        elif tex in "<>":
            front = ax == 0
            g = glyph[on]
            g[front] = ord(tex)
            glyph[on] = g
            f, bb = fg[on], bg[on]
            f[front] = (30, 30, 30)
            bb[front] = (250, 210, 40)
            fg[on], bg[on] = f, bb
        else:                                             # text across the face
            front = ax == 0
            seen_from_back = normal[on][:, 0] > 0
            u = np.where(seen_from_back, rel[:, 1], 1 - rel[:, 1])
            k = ((u - 0.25) / 0.5 * len(tex)).astype(int)
            mid = front & (k >= 0) & (k < len(tex)) & (np.abs(rel[:, 2] - 0.5) < 0.3)
            g = glyph[on]
            g[front] = 32
            g[mid] = np.frombuffer(tex.encode("ascii"), np.uint8)[k[mid]]
            glyph[on] = g
            f = fg[on]
            f[mid] = (255, 255, 255)
            fg[on] = f
    haze = np.array(w.theme["haze"], np.float32)
    fog = (np.clip((t - 30) / (FAR - 30), 0, 1) ** 1.25)[:, None]
    bg = _mix(bg, haze, fog)
    fg = _mix(fg, haze, np.minimum(1, fog * 1.1))
    rr, cc = np.divmod(idx, width)
    rr, cc = rr + r0, cc + c0
    fr.bg[rr, cc] = bg
    fr.fg[rr, cc] = fg
    fr.glyph[rr, cc] = glyph
    fr.depth[rr, cc] = t
    fr.alpha[rr, cc] = 1 - 0.5 * fog[:, 0]


def _model_colours(model: Model, body=None, clock: int = 0) -> np.ndarray:
    out = []
    for i, m in enumerate(model.materials):
        if m == "body":
            out.append(body)
        elif m == "rainbow":
            hue = (clock * 0.02 + i * 0.3) % 1
            out.append(tuple(int(127 + 120 * math.cos(TAU * (hue - s))) for s in (0, 1 / 3, 2 / 3)))
        elif m == "orb":
            pulse = 0.75 + 0.25 * math.sin(clock * 0.6)
            out.append(tuple(c * pulse for c in MATERIALS["orb"]))
        else:
            out.append(MATERIALS[m])
    return np.array(out, float)


@functools.lru_cache(maxsize=64)
def _static_colours(kind: str) -> np.ndarray:
    return _model_colours(MODELS[kind])


PARTICLE_SIZE = 0.05                 # metres: how big a spark or a speck of dust is


def draw_particles(fr: Frame, view: View, points: list):
    """Points (x, y, z, character, rgb, opacity): sparks, flames, dust, splashes; near ones cover
    more cells."""
    for x, y, z, ch, rgb, alpha in points:
        hit = view.project((x, y, z))
        if hit is None:
            continue
        c, r, depth = hit
        rc = view.fx * PARTICLE_SIZE / depth
        rr = rc * fr.aspect
        c0, c1 = max(0, int(c - rc)), min(fr.cols, int(c + rc) + 1)
        r0, r1 = max(0, int(r - rr)), min(fr.rows, int(r + rr) + 1)
        if c0 >= c1 or r0 >= r1:
            continue
        front = fr.depth[r0:r1, c0:c1] + 0.4 > depth
        fr.glyph[r0:r1, c0:c1][front] = ord(ch)
        fr.fg[r0:r1, c0:c1][front] = rgb
        fr.bg[r0:r1, c0:c1][front] = _mix(fr.bg[r0:r1, c0:c1][front], np.array(rgb, np.float32), 0.5)
        fr.depth[r0:r1, c0:c1][front] = depth
        fr.alpha[r0:r1, c0:c1][front] = alpha


def kart_particles(k: dict, clock: int, index: int, w: World) -> list:
    out = []
    cs, sn = math.cos(k["heading"]), math.sin(k["heading"])

    def at(fx, fy, fz):
        return k["x"] + cs * fx - sn * fy, k["y"] + sn * fx + cs * fy, max(0.0, k["z"]) + fz

    jitter = _hash(np.array([clock * 7 + index]), np.array([index * 13]), 5)[0]
    if k["drift"] and k["charge"] >= CHARGE_BLUE:
        rgb = (255, 150, 40) if k["charge"] >= CHARGE_ORANGE else (90, 170, 255)
        for side in (-1, 1):
            for j in range(3):
                out.append((*at(-0.7 - 0.25 * j - 0.3 * jitter, side * (0.8 + 0.2 * j * jitter), 0.15 + 0.1 * j),
                            "*" if j % 2 == 0 else "+", rgb, 0.8))
    if k["boost"]:
        for j in range(4):
            rgb = ((255, 250, 160), (255, 200, 60), (255, 130, 30), (220, 60, 20))[j]
            out.append((*at(-1.15 - 0.3 * j - 0.25 * jitter, 0.18 * (1 if j % 2 else -1), 0.32), "*", rgb, 0.7))
    if k["z"] <= 0 and k["speed"] > 8 and not k["fall"]:
        s = w.surface_at(k["x"], k["y"])
        if s in "gsnd":
            rgb = {"g": (120, 100, 60), "s": (230, 200, 140), "n": (250, 250, 255), "d": (150, 116, 82)}[s]
            for side in (-1, 1):
                out.append((*at(-1.1 - jitter, side * 0.7, 0.2 + 0.3 * jitter), ".", rgb, 0.6))
    if k["fall"]:
        for j in range(6):
            a = j * TAU / 6 + clock * 0.3
            out.append((k["x"] + math.cos(a) * 1.4, k["y"] + math.sin(a) * 1.4, 0.3, "~", (150, 210, 255), 0.6))
    if k["landed"]:
        for side in (-1, 1):
            out.append((*at(0.0, side * 1.2, 0.1), ".", (230, 230, 230), 0.5))
    return out


# ---------------------------------------------------------------------------
# The HUD: text on the ASCII screen, a 3 x 5 pixel font on the unipixel screen
# ---------------------------------------------------------------------------

WHITE, GREY, YELLOW = (240, 240, 245), (160, 165, 180), (255, 220, 70)
ORDINALS = {1: "ST", 2: "ND", 3: "RD"}


class Hud:
    """Text, big text, bars and boxes on a frame, placed on a grid of text cells: one cell per
    text cell on the ASCII screen, 4 x 6 unipixels per text cell on the unipixel screen."""

    def __init__(self, fr: Frame, pixel: bool):
        self.fr, self.pixel = fr, pixel
        self.ux, self.uy = (4, 6) if pixel else (1, 1)
        self.cols, self.rows = fr.cols // self.ux, fr.rows // self.uy

    def _region(self, x0, y0, x1, y1):
        f = self.fr
        return slice(max(0, int(y0)), min(f.rows, int(y1))), slice(max(0, int(x0)), min(f.cols, int(x1)))

    def panel(self, x, y, w, h, dim=0.3):
        """Darken a box (text cells), as behind the HUD's text."""
        ys, xs = self._region(x * self.ux, y * self.uy, (x + w) * self.ux, (y + h) * self.uy)
        self.fr.bg[ys, xs] *= dim
        self.fr.fg[ys, xs] *= dim
        if not self.pixel:
            self.fr.glyph[ys, xs] = 32
        self.fr.alpha[ys, xs] = 1.0
        self.fr.depth[ys, xs] = 0

    def text(self, x, y, s, rgb=WHITE, panel=True):
        s = s.upper() if self.pixel else s
        if panel:
            self.panel(x - 0.5 if self.pixel else x, y, len(s) + (0.75 if self.pixel else 0), 1)
        if not self.pixel:
            for i, ch in enumerate(s):
                cx, cy = int(x) + i, int(y)
                if 0 <= cx < self.fr.cols and 0 <= cy < self.fr.rows and 32 <= ord(ch) < 127:
                    self.fr.glyph[cy, cx] = ord(ch)
                    self.fr.fg[cy, cx] = rgb
            return
        self._pixels(int(x * 4), int(y * 6) + 1, s, rgb, 1)

    def _pixels(self, px, py, s, rgb, size):
        f = self.fr
        for i, ch in enumerate(s):
            bits = FONT.get(ch)
            if bits is None:
                continue
            ys, xs = np.nonzero(bits)
            for dy in range(size):
                for dx in range(size):
                    yy = py + ys * size + dy
                    xx = px + i * 4 * size + xs * size + dx
                    ok = (yy >= 0) & (yy < f.rows) & (xx >= 0) & (xx < f.cols)
                    f.bg[yy[ok], xx[ok]] = rgb
                    f.fg[yy[ok], xx[ok]] = rgb
                    f.glyph[yy[ok], xx[ok]] = ord("#")
                    f.alpha[yy[ok], xx[ok]] = 1.0

    def big_size(self, s, size) -> tuple:
        """(width, height) of big text in text cells."""
        if self.pixel:
            return len(s) * 4 * size * 3 / 4, 5 * size * 3 / 6
        return len(s) * (3 * 2 * size + 2), 5 * size

    def big(self, x, y, s, rgb, size=1, shadow=True):
        """Big letters from the pixel font: '#' blocks on the ASCII screen, unipixels on the other."""
        s = s.upper()
        f = self.fr
        if self.pixel:
            for off, colour in (((1, 1), (20, 20, 30)), ((0, 0), rgb)) if shadow else (((0, 0), rgb),):
                self._pixels(int(x * 4) + off[0] * size, int(y * 6) + off[1] * size, s, colour, size * 3)
            return
        for i, ch in enumerate(s):
            bits = FONT.get(ch)
            if bits is None:
                continue
            for (r, c) in zip(*np.nonzero(bits)):
                for dy in range(size):
                    yy = int(y) + r * size + dy
                    for dx in range(2 * size):
                        xx = int(x) + i * (6 * size + 2) + c * 2 * size + dx
                        if 0 <= yy < f.rows and 0 <= xx < f.cols:
                            f.glyph[yy, xx] = ord("#")
                            f.fg[yy, xx] = rgb
                            f.bg[yy, xx] = np.array(rgb) * 0.45
                            f.alpha[yy, xx] = 1.0
                            f.depth[yy, xx] = 0

    def centred_big(self, y, s, rgb, size=1):
        w, _ = self.big_size(s, size)
        self.big((self.cols - w) / 2, y, s, rgb, size)

    def bar(self, x, y, width, share, rgb, back=(50, 50, 60)):
        full = int(round(width * max(0.0, min(1.0, share))))
        if self.pixel:
            ys, xs = self._region(x * 4, y * 6 + 2, (x + width) * 4, y * 6 + 5)
            self.fr.bg[ys, xs] = back
            self.fr.fg[ys, xs] = back
            ys, xs = self._region(x * 4, y * 6 + 2, (x + full) * 4, y * 6 + 5)
            self.fr.bg[ys, xs] = rgb
            self.fr.fg[ys, xs] = rgb
            self.fr.alpha[y * 6 + 2:y * 6 + 5, x * 4:(x + width) * 4] = 1.0
            return
        self.text(x, y, "=" * full, rgb, panel=False)
        self.text(x + full, y, "-" * (width - full), back, panel=False)

    def minimap(self, x, y, width, w: World, karts: list, player: int):
        """The circuit seen from above, north up, with every kart on it."""
        f = self.fr
        nw = width * self.ux
        nh = int(round(nw * (f.aspect if not self.pixel else 1.0)))
        x0, y0 = int(x * self.ux), int(y * self.uy)
        key = (w.index, nw, nh)
        if w.minimap is None or w.minimap[0] != key:
            band = (w.station >= 0) & (np.abs(np.nan_to_num(w.lateral, nan=99.0)) <= HALF + KERB)
            full = band[::-1]                                             # the road itself, north up
            xs = np.linspace(0, MAP, nw + 1).astype(int)[:-1]
            ys = np.linspace(0, MAP, nh + 1).astype(int)[:-1]
            road = np.maximum.reduceat(np.maximum.reduceat(full, ys, axis=0), xs, axis=1)
            w.minimap = (key, road)
        road = w.minimap[1]
        ys, xs = self._region(x0, y0, x0 + nw, y0 + nh)
        sub_bg = f.bg[ys, xs]
        sub_bg *= 0.35
        rr, cc = np.nonzero(road[:sub_bg.shape[0], :sub_bg.shape[1]])
        f.bg[ys, xs][rr, cc] = (150, 150, 160)
        f.fg[ys, xs][rr, cc] = (200, 200, 210)
        f.glyph[ys, xs] = 32 if not self.pixel else ord("#")
        f.alpha[ys, xs] = 1.0
        f.depth[ys, xs] = 0
        for i, (kx, ky) in sorted(enumerate(karts), key=lambda e: e[0] == player):
            c = x0 + int(kx / MAP * nw)
            r = y0 + int((MAP - ky) / MAP * nh)
            rgb = DRIVERS[i][1]
            for dr, dc in ((0, 0), (0, 1), (1, 0), (1, 1)) if self.pixel else ((0, 0),):
                if 0 <= r + dr < f.rows and 0 <= c + dc < f.cols:
                    f.bg[r + dr, c + dc] = rgb if self.pixel else np.array(rgb) * 0.5
                    f.fg[r + dr, c + dc] = rgb if not self.pixel else rgb
                    f.glyph[r + dr, c + dc] = ord("@" if i == player else "o")


def clock_text(frames: int) -> str:
    cs = frames * 100 // FPS
    return f"{cs // 6000}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def draw_hud(fr: Frame, hud: Hud, w: World, kv: list, race: dict, items: dict, player: int, records: Unit | None):
    k = kv[player]
    tc, tr = hud.cols, hud.rows
    phase = race["phase"]
    lap = lap_of(k["run"], w)
    hud.text(1, 1, f"LAP {lap}/{LAPS}", WHITE)
    hud.text(1, 2, clock_text(k["finish"] or race["clock"]), YELLOW)
    if records is not None:
        best = RECORDS.get(records, f"kart_best{w.index}")
        if best:
            hud.text(1, 3, f"BEST {clock_text(best)}", GREY)
    order = [race[f"p{p}"] for p in range(KARTS)]
    place = order.index(player) + 1
    mw = max(10, tc // 6)                             # the minimap, bottom left under the drivers
    mh = mw * (fr.aspect if not hud.pixel else 1.0) * hud.ux / hud.uy
    shown = range(KARTS)
    if 5 + KARTS > tr - mh - 1:                       # a short screen (a browser's coarser grid): only
        first = min(max(0, place - 2), KARTS - 3)     # the drivers around you, and a smaller map
        shown = range(first, first + 3)
        room = tr - 1 - (5 + len(shown)) - 0.5
        if mh > room:
            mw = max(6, int(mw * room / mh))
            mh = mw * (fr.aspect if not hud.pixel else 1.0) * hud.ux / hud.uy
    for row, p in enumerate(shown):
        i = order[p]
        hud.text(1, 5 + row, f"{p + 1} {DRIVERS[i][0]:<5}", DRIVERS[i][1] if i != player else WHITE)
    size = 2 if tc > 70 else 1
    bw, _ = hud.big_size(str(place), size)
    hud.big(tc - bw - 6, 1, str(place), DRIVERS[player][1], size)
    hud.text(tc - 5, 1, ORDINALS.get(place, "TH"), WHITE, panel=False)
    item = k["item"]
    label = ITEM_NAMES[(race["clock"] // 3) % 3 + 1] if k["roulette"] else ITEM_NAMES.get(item, "")
    box = f"[ {label:^5} ]"
    hud.text(tc // 2 - len(box) // 2, 1, box, YELLOW if item or k["roulette"] else GREY)
    kmh = int(abs(k["speed"]) * 3.6)
    hud.text(tc - 16, tr - 3, f"{kmh:3d} KM/H" if hud.pixel else f"{kmh:3d} km/h", WHITE)
    vclass = CLASSES[KLASS_OF[race["klass"]]]
    hud.bar(tc - 16, tr - 2, 14, abs(k["speed"]) / (vclass * BOOST_FACTOR),
            (255, 150, 40) if k["boost"] else (90, 210, 120))
    if k["drift"]:
        rgb = (255, 150, 40) if k["charge"] >= CHARGE_ORANGE else (90, 170, 255) if k["charge"] >= CHARGE_BLUE \
            else (150, 150, 160)
        hud.text(tc - 16, tr - 4, "DRIFT", rgb, panel=False)
        hud.bar(tc - 10, tr - 4, 8, k["charge"] / CHARGE_ORANGE, rgb)
    hud.minimap(1, tr - mh - 1, mw, w, [(o["x"], o["y"]) for o in kv], player)
    if phase == COUNTDOWN:
        n = 1 + race["countdown"] // FPS
        if n <= 3:
            hud.centred_big(tr // 3, str(n), (255, 90, 70), 2 if tc > 70 else 1)
    elif race["clock"] < FPS and phase == RACING:
        hud.centred_big(tr // 3, "GO!", (90, 230, 110), 2 if tc > 70 else 1)
    if race["banner"]:
        text, rgb = {FINAL_LAP: ("FINAL LAP", YELLOW), FINISH_BANNER: ("FINISH!", WHITE)}[race["banner_kind"]]
        hud.centred_big(tr // 3 - 2, text, rgb, 1)
    if k["wrong"] > 20 and phase == RACING and (race["clock"] // 8) % 2:
        hud.centred_big(tr // 3 + 4, "WRONG WAY", (255, 80, 60), 1)
    if phase == RESULTS:
        draw_results(hud, kv, race, player, w)


def draw_results(hud: Hud, kv: list, race: dict, player: int, w: World):
    tc, tr = hud.cols, hud.rows
    w = 34
    x = (tc - w) // 2
    y = max(2, tr // 2 - 6)
    hud.panel(x - 1, y - 1, w + 2, 12, 0.2)
    hud.text(x + w // 2 - 4, y, "RESULTS", YELLOW, panel=False)
    leader = None
    for p in range(KARTS):
        i = race[f"p{p}"]
        k = kv[i]
        if k["finish"]:
            leader = leader or k["finish"]
            time = clock_text(k["finish"]) if p == 0 else f"+{clock_text(k['finish'] - leader)}"
        else:                                         # still racing: its time at its pace so far
            done = max(1, k["run"] - w.n)
            estimate = int(race["clock"] * (kart_goal(w) - w.n) / done)
            time = f"~+{clock_text(max(0, estimate - (leader or estimate)))}"
        rgb = WHITE if i == player else DRIVERS[i][1]
        hud.text(x + 1, y + 2 + p, f"{p + 1}  {DRIVERS[i][0]:<6} {time:>10}", rgb, panel=False)
    hud.text(x + 1, y + 9, "ENTER again  <- -> track", GREY, panel=False)
    hud.text(x + 1, y + 10, "ESC menu", GREY, panel=False)


def compose(fr: Frame, mode: str) -> dict:
    """The frame as screen Units. ASCII: characters, foreground and background codes (palette
    Unit). Unipixel: one code per unipixel, its colour and its opacity (unipixel palette Unit)."""
    if mode == "ascii":
        return {"mode": "ascii", "cols": fr.cols, "rows": fr.rows,
                "glyphs": Unit.from_chars(fr.glyph.tobytes().decode("ascii")),
                "fg": codes_unit(quantise(np.clip(fr.fg, 0, 255), dither=False)),
                "bg": codes_unit(quantise(np.clip(fr.bg, 0, 255), dither=False))}
    colour = _mix(fr.bg, fr.fg, COVER[fr.glyph][..., None])
    level = np.clip(np.rint(fr.alpha * OPACITIES) - 1, 0, OPACITIES - 1).astype(np.int32)
    codes = quantise(np.clip(colour, 0, 255)) * OPACITIES + level
    return {"mode": "unipixel", "cols": fr.cols, "rows": fr.rows, "codes": codes_unit(codes)}


def render_process(w: World, camera: Unit, karts: list, items: Unit, boxes: Unit, race: Unit,
                   mode: str, cols: int, rows: int, aspect: float, player: int = 0,
                   records: Unit | None = None, hud: bool = True, menu=None) -> dict:
    """Everything the camera sees, then the HUD, as screen Units."""
    cam = CAMERA.read(camera)
    r = RACE.read(race)
    clock = r["clock"] + r["countdown"]
    pixel = mode == "unipixel"
    fr = Frame(cols, rows, 1.0 if pixel else aspect)
    view = View(cam, cols, rows, fr.aspect)
    kv = [KART.read(k) for k in karts]
    iv = ITEMS.read(items)
    bv = BOXES.read(boxes)
    slicks = [(iv[f"x{s}"], iv[f"y{s}"]) for s in range(ITEM_SLOTS) if iv[f"kind{s}"] == SLICK]
    draw_sky(fr, view, w, clock)
    draw_ground(fr, view, w, clock, [(k["x"], k["y"], k["z"], k["heading"]) for k in kv], {"slicks": slicks})
    placed, centres, radii, colours = scenery(w)
    v = centres - view.C                                   # cull the whole scenery at once
    z, x = v @ view.f, v @ view.r
    far = 120.0 if WEB else SCENERY_FAR
    seen = (z > -radii) & (z < far + radii) & (np.abs(x) - radii < (z + radii) * cols / 2 / view.fx)
    for i in np.nonzero(seen)[0]:
        p = placed[i]
        draw_model(fr, view, p.model, None, 0.0, 1.0, colours[i], w, clock, placed=p)
    for b, (bx, by) in enumerate(w.boxes[:BOX_SLOTS]):
        wait = bv[f"b{b}"]
        if wait > 25:
            continue
        grow = 1.0 - wait / 25
        draw_model(fr, view, MODELS["itembox"], (bx, by, 1.15 + 0.15 * math.sin(clock * 0.1 + b)),
                   clock * 0.05 + b, grow, _model_colours(MODELS["itembox"], clock=clock + b * 9), w, clock)
    for s in range(ITEM_SLOTS):
        if iv[f"kind{s}"] == ORB:
            draw_model(fr, view, MODELS["orb"], (iv[f"x{s}"], iv[f"y{s}"], 0.6), clock * 0.3, 1.0,
                       _model_colours(MODELS["orb"], clock=clock), w, clock)
    points = []
    for i, k in enumerate(kv):
        bounce = 0.03 * math.sin(clock * 1.3 + i) if k["z"] <= 0 and abs(k["speed"]) > 1 else 0.0
        model = MODELS["kart_seat" if i == player and cam["view"] == 1 else "kart"]
        draw_model(fr, view, model, (k["x"], k["y"], k["z"] + bounce), k["heading"], 1.0,
                   _model_colours(model, body=DRIVERS[i][1]), w, clock)
        points += kart_particles(k, clock, i, w)
    for s in range(ITEM_SLOTS):
        if iv[f"kind{s}"] == ORB:
            for j in range(3):
                a = clock * 0.5 + j * 2.1
                points.append((iv[f"x{s}"] + math.cos(a) * 0.6, iv[f"y{s}"] + math.sin(a) * 0.6, 0.6, "*",
                               (200, 250, 255), 0.6))
    draw_particles(fr, view, points)
    h = Hud(fr, pixel)
    if hud:
        draw_hud(fr, h, w, kv, r, iv, player, records)
    if menu is not None:
        draw_menu(h, menu, records)
    return compose(fr, mode)


MENU_ITEMS = ("track", "speed", "screen", "view")
SCREENS = ("ascii", "unipixel")
SCREEN_NAMES = {"ascii": "ASCII", "unipixel": "UNIPIXELS"}
VIEW_NAMES = {0: "BEHIND", 1: "DRIVER", 2: "HIGH"}


def draw_menu(h: Hud, menu: dict, records: Unit | None):
    tc, tr = h.cols, h.rows
    size = 2 if tc > 120 and not h.pixel else 1
    h.panel(tc // 2 - 22, 1, 44, tr - 2, 0.45)
    h.centred_big(2, "UNIT KART", (255, 220, 70), size)
    _, title_h = h.big_size("UNIT KART", size)
    sub = "A KART RACE IN ASCII, OVER A 3D ENGINE" if not h.pixel else "A KART RACE IN UNIPIXELS"
    h.text((tc - len(sub)) // 2, int(3 + title_h), sub, GREY, panel=False)
    values = {"track": TRACKS[menu["track"]]["name"], "speed": menu["klass"],
              "screen": SCREEN_NAMES[menu["screen"]], "view": VIEW_NAMES[menu["view"]]}
    y0 = int(5 + title_h)
    gap = 2 if tr - y0 >= 15 else 1
    for i, name in enumerate(MENU_ITEMS):
        chosen = i == menu["row"]
        line = f"{name.upper():<7} {'<' if chosen else ' '} {values[name].upper():^12} {'>' if chosen else ' '}"
        h.text((tc - len(line)) // 2, y0 + gap * i, line, YELLOW if chosen else WHITE, panel=False)
    best = RECORDS.get(records, f"kart_best{menu['track']}") if records is not None else 0
    note = f"BEST {clock_text(best)}" if best else "NO RECORD YET"
    below = y0 + gap * len(MENU_ITEMS) + 1
    h.text((tc - len(note)) // 2, below, note, (120, 230, 140), panel=False)
    go = "ENTER RACE   ESC BACK"
    h.text((tc - len(go)) // 2, below + gap, go, WHITE, panel=False)
    for j, line in enumerate(("ARROWS DRIVE  SPACE HOP + DRIFT  E ITEM",
                              "V VIEW  T SCREEN  P PAUSE  U UNITS")):
        h.text((tc - len(line)) // 2, max(below + gap + 2, tr - 3) + j, line, GREY, panel=False)


# ---------------------------------------------------------------------------
# A race: the processes in order, every frame
# ---------------------------------------------------------------------------

class Race:
    """Six karts on one circuit. `step` runs every process once; `render` makes the screen."""

    def __init__(self, track: int = 0, klass: str = "normal", seed: int = 1, autopilot: bool = False,
                 view: int = 0):
        self.track, self.klass, self.autopilot = track, klass, autopilot
        self.w = world(track)
        sky_bake(self.w)                                    # the circuit's looks, made once
        ground_bake(self.w)
        self.rng = random.Random(seed)
        self.karts = grid_karts(self.w, klass, self.rng)
        self.controls = [CONTROLS.new() for _ in range(KARTS)]
        self.items, self.boxes = ITEMS.new(), BOXES.new()
        self.race = RACE.new(phase=COUNTDOWN, countdown=3 * FPS + 45, track=track, klass=KLASS_OF.index(klass),
                             **{f"p{i}": i for i in range(KARTS)})
        x, y, ang = self.w.point(KART.get(self.karts[0], "station"))
        self.camera = camera_process(CAMERA.new(x=x, y=y, yaw=ang % TAU, view=view), self.karts[0])
        self.recorded = False

    def step(self, held: set = frozenset()):
        w = self.w
        before = list(self.karts)
        r = RACE.read(self.race)
        me = KART.read(self.karts[0])
        controls = []
        for i, kart in enumerate(self.karts):
            if i == 0 and not self.autopilot and not me["finish"]:
                controls.append(input_process(held))
            else:
                controls.append(driver_process(kart, w, self.karts, self.race, i))
        self.controls = controls
        lead = me["run"]
        moved = []
        for i, (kart, c) in enumerate(zip(self.karts, controls)):
            catch = 0.0
            if i:                                       # the field stays together, a little
                gap = KART.get(kart, "run") - lead
                catch = 0.06 if gap < -80 else -0.04 if gap > 120 else 0.0
            moved.append(kart_process(kart, c, w, self.race, catch))
        self.items, self.boxes, moved = items_process(self.items, self.boxes, moved, controls, w, self.race, self.rng)
        moved = contact_process(moved, w)
        held_names = set(held) if r["phase"] == COUNTDOWN and not self.autopilot else set()
        self.race, self.karts = race_process(self.race, before, moved, w, held_names)
        self.camera = camera_process(self.camera, self.karts[0])

    def set_view(self, view: int):
        self.camera = CAMERA.set(self.camera, view=view)

    def phase(self) -> int:
        return RACE.get(self.race, "phase")

    def record(self, records: Unit | None) -> Unit | None:
        """Your race time on this circuit, when you finish one: the best kept in the records Unit."""
        if records is None or self.recorded or self.autopilot:
            return records
        me = KART.read(self.karts[0])
        if not me["finish"]:
            return records
        self.recorded = True
        name = f"kart_best{self.track}"
        best = RECORDS.get(records, name)
        records = RECORDS.set(records, **{name: me["finish"] if not best else min(best, me["finish"])})
        if RACE.get(self.race, "p0") == 0:
            records = RECORDS.set(records, kart_wins=RECORDS.get(records, "kart_wins") + 1)
        save_records(records)
        return records

    def render(self, mode: str, cols: int, rows: int, aspect: float, records=None, menu=None) -> dict:
        return render_process(self.w, self.camera, self.karts, self.items, self.boxes, self.race, mode,
                              cols, rows, aspect, 0, records, hud=menu is None, menu=menu)


# ---------------------------------------------------------------------------
# Sound: what a frame calls for, by comparing the race before and after it
# ---------------------------------------------------------------------------

def snapshot(race: Race) -> dict:
    r = RACE.read(race.race)
    k = KART.read(race.karts[0])
    order = [r[f"p{p}"] for p in range(KARTS)]
    return {"phase": r["phase"], "light": 1 + r["countdown"] // FPS, "lap": k["run"] // race.w.n,
            "place": order.index(0) + 1, "item": k["item"], "roulette": k["roulette"], "boost": k["boost"],
            "z": k["z"], "vz": k["vz"], "landed": k["landed"], "spin": k["spin"], "fall": k["fall"],
            "bump": k["bump"], "charge": k["charge"], "drift": k["drift"], "finish": k["finish"],
            "speed": k["speed"], "clock": r["clock"]}


def sounds(a: dict, b: dict) -> list:
    out = []
    if b["phase"] == COUNTDOWN:
        return ["beep"] if b["light"] < a["light"] and b["light"] <= 3 else []
    if a["phase"] == COUNTDOWN:
        return ["go"]
    if b["finish"] and not a["finish"]:
        return ["win" if b["place"] == 1 else "end"]
    if b["lap"] > a["lap"] and b["lap"] >= 2 and not b["finish"]:
        out.append("level" if b["lap"] == LAPS else "lap")
    if b["roulette"] and b["roulette"] % 4 == 0:
        out.append("item")
    if b["item"] and not a["item"]:
        out.append("get")
    if not b["item"] and a["item"]:
        out.append({TURBO: "turbo", ORB_ITEM: "orb", SLICK_ITEM: "slick"}[a["item"]])
    if b["boost"] > a["boost"] + 4 and a["item"] != TURBO:
        out.append("turbo")
    if b["z"] > 0 >= a["z"]:
        out.append("jump" if b["vz"] > HOP + 1 else "hop")
    if b["landed"] > a["landed"]:
        out.append("land")
    if b["spin"] > a["spin"]:
        out.append("spin")
    if b["fall"] > a["fall"]:
        out.append("splash")
    if b["bump"] > a["bump"] + 2:
        out.append("bump")
    if b["drift"] and ((a["charge"] < CHARGE_BLUE <= b["charge"]) or (a["charge"] < CHARGE_ORANGE <= b["charge"])):
        out.append("spark")
    if b["place"] < a["place"]:
        out.append("pass")
    return out


# ---------------------------------------------------------------------------
# The window: paints the screen Units
# ---------------------------------------------------------------------------

class Window:
    """Paints a screen: the ASCII screen as characters in their colours on their background
    colours, the unipixel screen as an LED panel, each unipixel laid over the last frame at its
    opacity."""

    def __init__(self, pygame, surface):
        self.pg, self.surface = pygame, surface
        self.glyphs: dict = {}
        self.font = None
        self.font_cell = None
        self.prev = None
        self.grille = None

    def grid(self, mode: str) -> tuple:
        width, height = self.surface.get_size()
        if mode == "ascii":                            # (a browser runs numpy slower: fewer cells)
            cols = 84 if WEB else max(96, min(160, width // 8))
            cw = width // cols
            ch = max(cw * 2, 10)
            return cols, height // ch, cw / ch, (cw, ch)
        p = max(3, width // (112 if WEB else 180))
        return width // p, height // p, 1.0, (p, p)

    def _font(self, cw: int, ch: int):
        if self.font_cell != (cw, ch):
            path = font_file("dejavusansmono", "monospace")
            pg = self.pg
            size = max(6, int(cw / 0.6))
            self.font = _load_font(pg, path, size)
            while size > 6 and (self.font.size("M")[0] > cw or self.font.get_linesize() > ch + 2):
                size -= 1
                self.font = _load_font(pg, path, size)
            self.font_cell, self.glyphs = (cw, ch), {}
        return self.font

    def paint(self, screen: dict, mode: str):
        pg = self.pg
        cols, rows = screen["cols"], screen["rows"]
        _, _, _, (cw, ch) = self.grid(mode)
        width, height = self.surface.get_size()
        ox, oy = (width - cols * cw) // 2, (height - rows * ch) // 2
        self.surface.fill((0, 0, 0))
        if mode == "ascii":
            glyph = np.frombuffer(screen["glyphs"].text.encode("ascii"), np.uint8).reshape(rows, cols)
            fg = unit_codes(screen["fg"]).reshape(rows, cols)
            bg = RGB_LUT[unit_codes(screen["bg"]).reshape(rows, cols)]
            back = pg.surfarray.make_surface(np.ascontiguousarray(bg.swapaxes(0, 1)))
            self.surface.blit(pg.transform.scale(back, (cols * cw, rows * ch)), (ox, oy))
            font = self._font(cw, ch)
            rr, cc = np.nonzero(glyph != 32)
            keys = glyph[rr, cc].astype(np.int32) * 256 + fg[rr, cc]
            blits = []
            cache = self.glyphs
            for key, r, c in zip(keys.tolist(), rr.tolist(), cc.tolist()):
                surf = cache.get(key)
                if surf is None:
                    surf = cache[key] = font.render(chr(key >> 8), True, tuple(int(v) for v in RGB_LUT[key & 255]))
                blits.append((surf, (ox + c * cw, oy + r * ch)))
            self.surface.blits(blits, doreturn=False)
            return
        SCREEN.paint(pg, self.surface, unit_codes(screen["codes"]).reshape(rows, cols), cw, (ox, oy))


def _load_font(pg, path, size):
    return pg.font.Font(path, size)


KEYS = {"accel": ("K_UP", "K_w"), "brake": ("K_DOWN", "K_s"), "left": ("K_LEFT", "K_a"),
        "right": ("K_RIGHT", "K_d"), "drift": ("K_SPACE", "K_LSHIFT", "K_RSHIFT"),
        "item": ("K_e", "K_x", "K_LCTRL", "K_RCTRL")}
PAD = {"up": "accel", "down": "brake", "left": "left", "right": "right"}
TOUCH_NAMES = {"left": "left", "right": "right", "gas": "accel", "brake": "brake", "drift": "drift",
               "item": "item"}


def touch_layouts() -> dict:
    """On-screen buttons: the menu, the race (steer left, pedals and drift and item right), the
    results."""
    from unittouch import BACK, PAUSE, Button, dpad, top
    go = Button("go", "a", "GO", held=False, key="K_RETURN", char="\r")
    return {
        "menu": dpad(go, keys=True) + top(BACK),
        "race": [Button("left", "steer_left", "<"), Button("right", "steer_right", ">"),
                 Button("gas", "a", "GAS"), Button("brake", "b", "BRAKE"), Button("drift", "c", "DRIFT"),
                 Button("item", "d", "ITEM")] + top(BACK, PAUSE, ("VIEW", "K_v", "v"), ("SCREEN", "K_t", "t")),
        "results": dpad(Button("again", "a", "AGAIN", held=False, key="K_RETURN", char="\r"),
                        horizontal_only=True, keys=True) + top(BACK),
    }
PAD_BUTTONS = {0: "accel", 1: "brake", 2: "item", 3: "item", 4: "drift", 5: "drift"}


def held_keys(pygame, pads=None, touch=None) -> set:
    pressed = pygame.key.get_pressed()
    held = {name for name, keys in KEYS.items() if any(pressed[getattr(pygame, k)] for k in keys)}
    if touch is not None:
        held |= {TOUCH_NAMES[n] for n in touch.held() if n in TOUCH_NAMES}
    if pads is not None:
        held |= {PAD[d] for d in pads.held()}
        held |= {PAD_BUTTONS[b] for b in pads.buttons() if b in PAD_BUTTONS}
    return held


async def play(pygame, surface=None, frames: int | None = None, autopilot: bool = False, audio=None, pads=None,
               track: int = 0, klass: str = "normal", screen: str = "ascii", view: int = 0, touch=None) -> bool:
    """The menu (over a race the computer drives), then races, until Esc on the menu (True) or
    the window closes (False)."""
    if surface is None:
        info = pygame.display.Info()
        size = (min(1600, int(info.current_w * 0.9)), min(1000, int(info.current_h * 0.85)))
        surface = pygame.display.set_mode(size)
        pygame.display.set_caption("Unit Kart")
    if audio is None or pads is None:
        from unitpad import Gamepads
        from unitsound import Audio
        audio, pads = audio or Audio(pygame), pads or Gamepads(pygame)
    if touch is None:
        from unittouch import Touch
        touch = Touch(pygame, surface)
    layouts = touch_layouts()
    win = Window(pygame, surface)
    clock = pygame.time.Clock()
    records = load_records()
    if screen == "unipixel":
        SCREEN.on = True                           # one switch for the whole arcade (F2)
    menu = {"track": track, "klass": klass, "screen": "unipixel" if SCREEN.on else "ascii", "view": view, "row": 0}
    in_menu = not autopilot
    race = Race(track, klass, autopilot=True, view=view) if in_menu else Race(track, klass, autopilot=autopilot,
                                                                              view=view)
    paused, show_units, frame = False, False, 0
    was = set()
    last_frame = time.perf_counter()

    def loading():
        """A word on the screen while a circuit is built for the first time."""
        if menu["track"] not in _BUILT:
            surface.fill((8, 10, 18))
            font = pygame.font.Font(font_file("dejavusansmono", "monospace"), max(18, surface.get_height() // 24))
            text = font.render(f"building {TRACKS[menu['track']]['name']} ...", True, (240, 220, 90))
            surface.blit(text, ((surface.get_width() - text.get_width()) // 2, surface.get_height() // 2))
            pygame.display.flip()
            _BUILT.add(menu["track"])

    def start():
        nonlocal race, in_menu
        loading()
        race = Race(menu["track"], menu["klass"], seed=random.randrange(1 << 30), view=menu["view"])
        in_menu = False

    def to_menu():
        nonlocal race, in_menu
        loading()
        race = Race(menu["track"], menu["klass"], seed=random.randrange(1 << 30), autopilot=True, view=menu["view"])
        in_menu = True

    while frames is None or frame < frames:
        touch.layout(layouts["menu" if in_menu else "results" if race.phase() == RESULTS else "race"])
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                audio.engine(None)
                return False
            touch.event(event)
            button = pads.event(event)
            key = event.key if event.type == pygame.KEYDOWN else None
            if key == pygame.K_F8:
                audio.toggle()
            if key == pygame.K_F2:
                SCREEN.toggle()
            if in_menu:
                if key in (pygame.K_ESCAPE, pygame.K_q) or button == "back":
                    audio.engine(None)
                    return True
                if key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE) or button in ("a", "start"):
                    start()
                    continue
                if key in (pygame.K_UP, pygame.K_w):
                    menu["row"] = (menu["row"] - 1) % len(MENU_ITEMS)
                elif key in (pygame.K_DOWN, pygame.K_s):
                    menu["row"] = (menu["row"] + 1) % len(MENU_ITEMS)
                elif key in (pygame.K_LEFT, pygame.K_RIGHT, pygame.K_a, pygame.K_d):
                    step = 1 if key in (pygame.K_RIGHT, pygame.K_d) else -1
                    menu_change(menu, step)
                    if MENU_ITEMS[menu["row"]] in ("track", "speed"):
                        to_menu()
                    race.set_view(menu["view"])
                continue
            if key in (pygame.K_ESCAPE, pygame.K_q) or button == "back":
                to_menu()
            elif key == pygame.K_p or button == "start":
                paused = not paused
            elif key == pygame.K_v:
                menu["view"] = (menu["view"] + 1) % len(VIEWS)
                race.set_view(menu["view"])
            elif key == pygame.K_t:
                SCREEN.toggle()
            elif key == pygame.K_u:
                show_units = not show_units
            elif race.phase() == RESULTS and key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                start()
            elif race.phase() == RESULTS and key in (pygame.K_LEFT, pygame.K_RIGHT):
                menu["track"] = (menu["track"] + (1 if key == pygame.K_RIGHT else -1)) % len(TRACKS)
                start()
        if in_menu:
            directions = pads.held()
            for d in directions - was:
                if d in ("up", "down"):
                    menu["row"] = (menu["row"] + (1 if d == "down" else -1)) % len(MENU_ITEMS)
                else:
                    menu_change(menu, 1 if d == "right" else -1)
                    if MENU_ITEMS[menu["row"]] in ("track", "speed"):
                        to_menu()
                    race.set_view(menu["view"])
            was = directions
        held = held_keys(pygame, pads, touch) if not in_menu else set()
        # A slow frame (a browser, a phone) runs a second step, so the race keeps to real time.
        now = time.perf_counter()
        steps = 2 if now - last_frame > 1.5 / FPS else 1
        last_frame = now
        for _ in range(steps if not paused else 0):
            before = snapshot(race)
            race.step(held)
            if not in_menu:
                audio.play(*sounds(before, snapshot(race)))
                records = race.record(records)
            elif race.phase() == RESULTS:
                to_menu()
        k = KART.read(race.karts[0])
        audio.engine(None if in_menu or paused else abs(k["speed"]) / (CLASSES[race.klass] * BOOST_FACTOR))
        menu["screen"] = "unipixel" if SCREEN.on else "ascii"
        cols, rows, aspect, _ = win.grid(menu["screen"])
        scr = race.render(menu["screen"], cols, rows, aspect, records, menu if in_menu else None)
        win.paint(scr, menu["screen"])
        if paused or show_units:
            _overlay(pygame, surface, race, scr, paused, show_units)
        touch.draw()
        pygame.display.flip()
        frame += 1
        clock.tick(FPS)
        await asyncio.sleep(0)
    audio.engine(None)
    return True


_BUILT: set = set()                       # circuits already built in this run (no loading word)


def menu_change(menu: dict, step: int):
    row = MENU_ITEMS[menu["row"]]
    if row == "track":
        menu["track"] = (menu["track"] + step) % len(TRACKS)
    elif row == "speed":
        menu["klass"] = KLASS_OF[(KLASS_OF.index(menu["klass"]) + step) % len(KLASS_OF)]
    elif row == "screen":
        SCREEN.toggle()
    else:
        menu["view"] = (menu["view"] + step) % len(VIEWS)


def _overlay(pygame, surface, race: Race, scr: dict, paused: bool, units: bool):
    """Pause, and the Units behind the frame (U)."""
    font = pygame.font.Font(font_file("dejavusansmono", "monospace"), max(14, surface.get_height() // 50))
    lines = ["PAUSED · P continues · Esc menu"] if paused else []
    if units:
        k = race.karts[0]
        lines += ["the Units of this frame:",
                  f"track    {len(race.w.track):>7} cells  depth {race.w.track.depth()}  (625 x 625 surfaces)",
                  f"line     {len(race.w.line_unit):>7} cells  ({race.w.n} centre-line points)",
                  f"scenery  {len(race.w.scenery_unit):>7} cells  ({len(race.w.objects)} objects)",
                  f"kart     {len(k):>7} cells  x {KARTS}",
                  f"items    {len(race.items):>7} cells   boxes {len(race.boxes)} cells",
                  f"race     {len(race.race):>7} cells   camera {len(race.camera)} cells"]
        if scr["mode"] == "ascii":
            lines += [f"screen   {len(scr['glyphs']):>7} characters + {len(scr['fg'])} fg + {len(scr['bg'])} bg codes"
                      f"  ({scr['cols']} x {scr['rows']})", f"palette  {len(PALETTE):>7} Colour cells"]
        else:
            lines += [f"screen   {len(scr['codes']):>7} unipixels ({scr['cols']} x {scr['rows']})",
                      f"palette  {len(UNIPALETTE):>7} Colour cells ({COLOURS} colours x {OPACITIES} opacities)"]
    y = surface.get_height() // 3
    for line in lines:
        img = font.render(line, True, (240, 240, 245))
        back = pygame.Surface((img.get_width() + 16, img.get_height() + 4))
        back.set_alpha(190)
        surface.blit(back, (surface.get_width() // 2 - img.get_width() // 2 - 8, y - 2))
        surface.blit(img, (surface.get_width() // 2 - img.get_width() // 2, y))
        y += img.get_height() + 6


# ---------------------------------------------------------------------------

def demo(frames: int, every: int, track: int, cols: int = 120, rows: int = 40):
    """A race the computer drives, printed as ASCII frames (characters only)."""
    race = Race(track, "normal", autopilot=True)
    for frame in range(frames):
        race.step()
        if frame % every == 0 or race.phase() == RESULTS:
            scr = race.render("ascii", cols, rows, 0.5)
            text = scr["glyphs"].text
            print("\n".join(text[r * cols:(r + 1) * cols] for r in range(rows)))
            k = KART.read(race.karts[0])
            print(f"frame {frame}  lap {lap_of(k['run'], race.w)}  speed {k['speed'] * 3.6:.0f} km/h\n")
        if race.phase() == RESULTS:
            break
    return race


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--track", type=int, default=0, choices=range(len(TRACKS)))
    p.add_argument("--speed", choices=list(CLASSES), default="normal")
    p.add_argument("--screen", choices=SCREENS, default="ascii")
    p.add_argument("--demo", type=int, nargs="?", const=600, metavar="FRAMES", help="print a computer race")
    p.add_argument("--every", type=int, default=150)
    p.add_argument("--screenshot", help="race a few seconds on autopilot and save a picture (testing)")
    args = p.parse_args(argv)
    if args.demo:
        demo(args.demo, args.every, args.track)
        return
    import pygame
    pygame.init()
    if args.screenshot:
        surface = pygame.display.set_mode((1280, 800))
        asyncio.run(play(pygame, surface, frames=8 * FPS, autopilot=True, track=args.track, klass=args.speed,
                         screen=args.screen))
        pygame.image.save(surface, args.screenshot)
    else:
        asyncio.run(play(pygame, None, track=args.track, klass=args.speed, screen=args.screen))
    pygame.quit()


if __name__ == "__main__":
    main()
