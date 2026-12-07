"""Unit Hopper: a moose runs along the shore of a Finnish lake, hopping spruces and ducking loons.

The game for when the network is down: one key to jump, one to duck, and the shore keeps
getting faster. Behind the moose the lake lies still, the spruce forest of the far shore and
its red sauna cabin mirrored in it; the sun crosses the sky, sets red, and the night brings the
moon, stars and northern lights. Everything is a Unit:

* The **field** is a depth-10 Unit of 3125 x 3125 cells (see unitgame.py), drawn fresh every
  frame: the far shore drifting slowly behind, clouds slower still, the near shore with its
  berries and stones moving at the moose's speed. With unipixels on (F2 in the arcade) the
  same scene is drawn straight onto the unipixel grid instead (`pixels`), in full colour.
* The **game state** is one Unit of typed cells: the hopper's height as a cell coordinate, its
  vertical speed as a signed cell, the distance run as ten base-5 digits (in field cells, so
  1/125 of a game unit), and the countdown to the next obstacle as six.
* The **obstacles** are a second Unit: four slots, each a position (six base-5 digits, in
  cells) and a kind (an int cell, 0 = empty slot).
* The **records** (the longest run) are the arcade's records Unit, saved between games.

The score is the distance run, in game units. The speed grows with it, from 0.32 to 0.62 game
units a frame. Saplings, spruces and woodpiles stand in the way from the start; mosquitoes
(hop them) start flying after 150, and loons (too high to hop into, too low to stand under:
duck) after 350.

    python examples/unit_hopper.py             # menu: play, or watch the computer
    python examples/unit_hopper.py --demo      # the computer plays, printed frames

Keys: space, ↑ or W jumps (tap for a little hop, hold for a full one); ↓ or S ducks (in the
air: drops faster); P pauses, U shows the Units, Q goes back to the menu / quits.
"""
from __future__ import annotations

import argparse
import math
import random

import numpy as np
from unitgame import (
    FINE,
    PANEL,
    RECORDS,
    SCALE,
    SIDE,
    X_PART,
    Y_PART,
    Canvas,
    Layout,
    field_rows,
    load_records,
    pressed,
    run,
    save_records,
    unit_lines,
)
from unitpixel import CYAN, DIM_TEXT, GREEN, RED, TEXT, YELLOW

from unikoodi import Unit

FPS = 30
GROUND = 21.0                         # the ground line, in game units from the top
HOP_X = 3.0                           # the hopper's left edge
STAND_W, STAND_H = 1.8, 2.0           # its box standing...
DUCK_W, DUCK_H = 2.4, 1.1             # ...and ducking
JUMP, GRAVITY, DROP = 0.78, 0.06, 0.18   # take-off speed, gravity, gravity while ducking in the air
SHORT_HOP = 0.3                       # letting go of the jump key early caps the rise at this speed
MIN_SPEED, MAX_SPEED, FULL_SPEED = 0.32, 0.62, 2500   # game units a frame; reached at this score
HOLD = 8                              # frames a terminal key press keeps the hopper ducked
EXACT = "exact"                       # in keys: held keys are reported every frame (the arcade)
HOLD_SPACE = True                     # the arcade reports a held space too (for the short hop)
SPAWN_X, OFFSET = SIDE + 1.0, 5.0     # obstacles enter here; stored as (x + OFFSET) cells
SLOTS = 4
MOSQUITOES_FROM, LOONS_FROM = 150, 350  # scores at which mosquitoes, and loons to duck under, appear
MILESTONE = 100                       # the border flashes every this many units
TITLE, PLAYING, PAUSED, OVER = range(4)

# Obstacle kinds: (width, top, bottom) in game units, bottom measured up from the ground.
SAPLING, SPRUCE, WOODPILE, MOSQUITO, LOON = 1, 2, 3, 4, 5
BOXES = {SAPLING: (0.9, 1.4, 0.0), SPRUCE: (1.0, 2.2, 0.0), WOODPILE: (2.7, 1.5, 0.0),
         MOSQUITO: (1.6, 1.6, 0.6),         # hop it: too low to duck under
         LOON: (1.6, 2.8, 1.7)}             # duck it: hits a standing moose, clears a ducked one

STATE = Layout(
    screen="int", auto="bool", show="int",
    feet="pos", vy=("signed", 1.5), duck=("count", 2), dist=("count", 10), next=("count", 6),
    frame=("count", 2), crash=("count", 2), flash=("count", 2), new_best="bool",
    armed="bool",                     # after a bonk: the jump key has been let go (so a held one
)                                     # does not start the next run at once)
OBSTACLES = Layout(**{f"{name}{i}": kind for i in range(SLOTS)
                      for name, kind in (("x", ("count", 6)), ("kind", "int"))})
get, put = STATE.get, STATE.set


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------

def score(s: Unit) -> int:
    return get(s, "dist") // SCALE


def speed_for(s: Unit) -> float:
    return MIN_SPEED + (MAX_SPEED - MIN_SPEED) * min(1.0, score(s) / FULL_SPEED)


def airborne(s: Unit) -> bool:
    return get(s, "feet") < GROUND - 1e-6


def hopper_box(s: Unit) -> tuple:
    """(x0, y0, x1, y1) of the hopper, in game units."""
    feet = get(s, "feet")
    ducked = get(s, "duck") and not airborne(s)
    w, h = (DUCK_W, DUCK_H) if ducked else (STAND_W, STAND_H)
    return HOP_X, feet - h, HOP_X + w, feet


def obstacles(o: Unit) -> list:
    """[(slot, x, kind)] of the slots in use."""
    out = []
    for i in range(SLOTS):
        kind = OBSTACLES.get(o, f"kind{i}")
        if kind:
            out.append((i, OBSTACLES.get(o, f"x{i}") / SCALE - OFFSET, kind))
    return out


def obstacle_box(x: float, kind: int) -> tuple:
    w, top, bottom = BOXES[kind]
    return x, GROUND - top, x + w, GROUND - bottom


def new_game(records: Unit, auto: bool = False, show: int = 0, screen: int = PLAYING) -> tuple:
    s = STATE.new(screen=screen, auto=auto, show=show, feet=GROUND, next=round(12 * SCALE))
    return s, OBSTACLES.new(), records


def choose_kind(points: int) -> int:
    kinds, weights = [SAPLING, SPRUCE, WOODPILE], [5, 3, 2]
    if points >= MOSQUITOES_FROM:
        kinds.append(MOSQUITO)
        weights.append(2)
    if points >= LOONS_FROM:
        kinds.append(LOON)
        weights.append(3)
    return random.choices(kinds, weights)[0]


def gap_after(kind: int, speed: float) -> float:
    """Game units until the next obstacle: always room to land and take off again."""
    air = 2 * JUMP / GRAVITY * speed                    # how far a hop carries
    least = air + BOXES[kind][0] + 2.5
    return random.uniform(least, least * 1.6 + 3)


def jump(s: Unit) -> Unit:
    return put(s, vy=-JUMP) if not airborne(s) else s


def physics(s: Unit, o: Unit) -> tuple:
    """One frame: the hopper falls or lands, the plain moves, obstacles enter and leave, and
    touching one ends the run."""
    for name in ("flash", "duck"):
        if get(s, name):
            s = put(s, **{name: get(s, name) - 1})
    speed = speed_for(s)
    before = score(s)
    s = put(s, dist=get(s, "dist") + round(speed * SCALE), frame=(get(s, "frame") + 1) % 24)
    if score(s) // MILESTONE > before // MILESTONE:
        s = put(s, flash=FPS)

    vy, feet = get(s, "vy"), get(s, "feet")
    if airborne(s) or vy < 0:
        vy += DROP if get(s, "duck") and vy > -0.3 else GRAVITY
        feet = feet + vy
        if feet >= GROUND:
            feet, vy = GROUND, 0.0
        s = put(s, feet=feet, vy=vy)

    move = round(speed * SCALE)
    for i, _, kind in obstacles(o):
        cells = OBSTACLES.get(o, f"x{i}") - move
        if cells / SCALE - OFFSET + BOXES[kind][0] < -1:
            o = OBSTACLES.set(o, **{f"kind{i}": 0})                   # gone off the left
        else:
            o = OBSTACLES.set(o, **{f"x{i}": cells})
    left = get(s, "next") - move
    if left <= 0:
        free = [i for i in range(SLOTS) if not OBSTACLES.get(o, f"kind{i}")]
        if free:
            kind = choose_kind(score(s))
            o = OBSTACLES.set(o, **{f"x{free[0]}": round((SPAWN_X + OFFSET) * SCALE),
                                    f"kind{free[0]}": kind})
            left = round(gap_after(kind, speed) * SCALE)
        else:
            left = 0
    s = put(s, next=left)

    hx0, hy0, hx1, hy1 = hopper_box(s)
    give = 0.15                                          # a little forgiveness at the edges
    for _, x, kind in obstacles(o):
        ox0, oy0, ox1, oy1 = obstacle_box(x, kind)
        if hx0 + give < ox1 and ox0 < hx1 - give and hy0 + give < oy1 and oy0 < hy1 - give:
            s = put(s, crash=FPS)
            if get(s, "screen") == PLAYING:
                return put(s, screen=OVER), o
            return new_game(None, True, get(s, "show"), TITLE)[:2]  # the menu's run restarts
    return s, o


def computer(s: Unit, o: Unit) -> Unit:
    """Hops what it must hop and ducks what it must duck, looking at the nearest obstacle."""
    speed = speed_for(s)
    ahead = [(x, kind) for _, x, kind in obstacles(o) if x + BOXES[kind][0] > HOP_X]
    if not ahead:
        return s
    x, kind = min(ahead)
    distance = x - (HOP_X + STAND_W)
    if kind == LOON:
        return put(s, duck=2) if distance < speed * 3 + 1.2 and not airborne(s) else s
    if distance < speed * 7 + 0.4:
        return jump(s)
    return s


def player(s: Unit, keys: set) -> Unit:
    """Jump on space, ↑ or W; duck on ↓ or S. With `exact` keys (reported every frame they
    are held) the duck lasts while the key is down, and letting go of the jump key while still
    rising cuts the hop short: tap for a little hop, hold for a full one. A terminal reports
    no let-go, so there a press is always a full hop, and a duck lasts HOLD frames."""
    exact = EXACT in keys
    jumping = pressed(keys, " ", "w", 259)              # KEY_UP
    if pressed(keys, "s", 258):                         # KEY_DOWN
        s = put(s, duck=2 if exact else HOLD)
    elif exact:
        s = put(s, duck=0)
    if jumping and not get(s, "duck"):
        s = jump(s)
    elif exact and not jumping and get(s, "vy") < -SHORT_HOP:
        s = put(s, vy=-SHORT_HOP)
    return s


def finish(s: Unit, records: Unit) -> tuple:
    """At the end of a run: update and save the records Unit."""
    points = score(s)
    if points <= RECORDS.get(records, "hopper_best"):
        return s, records
    records = RECORDS.set(records, hopper_best=points)
    save_records(records)
    return put(s, new_best=True), records


def tick(game: tuple, keys: set):
    s, o, records = game
    screen = get(s, "screen")
    if pressed(keys, "q", 27):
        return None if screen == TITLE else new_game(records, True, get(s, "show"), TITLE)
    if pressed(keys, "u"):
        s = put(s, show=(get(s, "show") + 1) % 3)
    if screen == TITLE:
        if pressed(keys, " ", 10, 13):
            return new_game(records, False, get(s, "show"))
        if pressed(keys, "c"):
            return new_game(records, True, get(s, "show"))
        return (*physics(computer(s, o), o), records)
    if screen == OVER:
        if get(s, "crash"):
            s = put(s, crash=get(s, "crash") - 1)
        starting = pressed(keys, " ", 10, 13, "w", 259)
        if not starting and get(s, "crash") < FPS - 10:  # let go, a moment after the bonk
            s = put(s, armed=True)
        elif starting and get(s, "armed"):
            return new_game(records, get(s, "auto"), get(s, "show"))
        return s, o, records
    if pressed(keys, "p"):
        return put(s, screen=PLAYING if screen == PAUSED else PAUSED), o, records
    if screen == PAUSED:
        return s, o, records
    s = computer(s, o) if get(s, "auto") else player(s, keys)
    s, o = physics(s, o)
    if get(s, "screen") == OVER and not get(s, "auto"):
        s, records = finish(s, records)
    return s, o, records


def sounds(before: tuple, after: tuple) -> list:
    """The sounds one frame calls for (see unitsound.py): hops, landings, milestones, the bonk."""
    a, b = before[0], after[0]
    if get(a, "screen") != PLAYING or get(b, "screen") not in (PLAYING, OVER):
        return []
    if get(b, "screen") == OVER:
        return ["crash"]
    out = []
    if airborne(b) and not airborne(a):
        out.append("jump")
    elif airborne(a) and not airborne(b):
        out.append("land")
    if get(b, "flash") > get(a, "flash"):
        out.append("milestone")
    return out




# ---------------------------------------------------------------------------
# Drawing: a Finnish lake shore
#
# The moose and what stands in its way are drawn with a pen and an ink: the pen is the field
# Canvas (where the ink is one character per part) or a unipixel Plane (where it is colours),
# so both screens show the same shapes. The scenery is drawn for each screen on its own.
# ---------------------------------------------------------------------------

LAKE_TOP = 17.0                        # the far shore: its forest stands on it, the lake below
FOREST_PERIOD = 50.0                   # the far shore repeats every this many game units
TREES = 110                            # spruces along one period of it
CABIN_X = 31.0                         # where on the far shore the red sauna cabin stands
CABIN_W = 1.3


def _hash(i) -> np.ndarray:
    return np.sin(np.asarray(i, np.float64) * 12.9898 + 78.233) * 43758.5453 % 1.0


def forest_height(x) -> np.ndarray:
    """How high the far shore's forest reaches above the lake at x (game units along it):
    a low ridge, and on it spruces, each a narrow spike, with a clearing for the cabin."""
    x = np.asarray(x, np.float64) % FOREST_PERIOD
    w = 2 * np.pi * x / FOREST_PERIOD
    ridge = 0.45 + 0.3 * np.sin(2 * w) + 0.18 * np.sin(5 * w + 1)
    spacing = FOREST_PERIOD / TREES
    i = np.floor(x / spacing).astype(np.int64)
    tree = np.zeros_like(x)
    for d in (-2, -1, 0, 1, 2):
        j = (i + d) % TREES
        cx = (j + 0.5 + 0.6 * (_hash(j) - 0.5)) * spacing
        dx = (x - cx + FOREST_PERIOD / 2) % FOREST_PERIOD - FOREST_PERIOD / 2
        tree = np.maximum(tree, 0.7 + 1.5 * _hash(j + 500) - np.abs(dx) * 3.6)
    clearing = np.abs((x - CABIN_X - CABIN_W / 2 + FOREST_PERIOD / 2) % FOREST_PERIOD - FOREST_PERIOD / 2) < 1.4
    return np.clip(ridge + np.where(clearing, 0.0, tree), 0.15, 2.9)


def _background() -> np.ndarray:
    """What never moves: the lake, the shore line and the mossy ground."""
    canvas = Canvas()
    canvas.rect(0, LAKE_TOP, SIDE, GROUND, "W")
    canvas.rect(0, GROUND, SIDE, GROUND + 0.12, "G")
    canvas.rect(0, GROUND + 0.12, SIDE, SIDE, "m")
    return canvas.cells


BACKGROUND = _background()
SHORE_PERIOD = round(FOREST_PERIOD * SCALE)            # cells


def _shore():
    """The far shore over one period, as its filled cells listed column by column: the forest,
    its broken reflection and the cabin. Each cell's Y_PART, column and character, and where each
    column's cells start."""
    ya, yb = round((LAKE_TOP - 3.0) * SCALE), round((LAKE_TOP + 2.2) * SCALE)
    h = forest_height((np.arange(SHORE_PERIOD) + 0.5) / SCALE)
    y = (np.arange(ya, yb) + 0.5)[:, None] / SCALE
    codes = np.zeros((yb - ya, SHORE_PERIOD), np.uint8)
    codes[(y >= LAKE_TOP - h) & (y < LAKE_TOP)] = ord("h")
    shimmer = (np.arange(ya, yb) // 31 % 3 != 2)[:, None]
    codes[(y >= LAKE_TOP) & (y < LAKE_TOP + 0.7 * h) & shimmer] = ord("r")
    c0, c1 = round(CABIN_X * SCALE), round((CABIN_X + CABIN_W) * SCALE)
    codes[(y[:, 0] >= LAKE_TOP - 0.75) & (y[:, 0] < LAKE_TOP), c0:c1] = ord("H")
    codes[(y[:, 0] >= LAKE_TOP - 1.05) & (y[:, 0] < LAKE_TOP - 0.75), c0 - 12:c1 + 12] = ord("j")
    column, row = np.nonzero(codes.T)
    return (Y_PART[ya + row].astype(np.int32), column.astype(np.int32), codes[row, column],
            np.searchsorted(column, np.arange(SHORE_PERIOD + 1)))


SHORE_Y, SHORE_COLUMN, SHORE_CODE, SHORE_START = _shore()


def draw_shore(canvas: Canvas, offset: int):
    """The far shore seen from `offset` (cells along the period)."""
    offset %= SHORE_PERIOD
    end = offset + FINE
    spans = ((offset, min(end, SHORE_PERIOD), offset), (0, max(0, end - SHORE_PERIOD), offset - SHORE_PERIOD))
    for a, b, shift in spans:
        i, j = SHORE_START[a], SHORE_START[b]
        canvas.cells[SHORE_Y[i:j] + X_PART[SHORE_COLUMN[i:j] - shift]] = SHORE_CODE[i:j]


CLOUDS = [(3.0, 4.0, 1.0), (14.0, 2.5, 0.8), (24.0, 6.0, 1.2), (31.0, 3.5, 0.9)]   # x, y, size
BERRIES = [(i * 2.9 % 31, 21.6 + (i * 7 % 5) * 0.6, 0.11 + (i * 3 % 4) * 0.03, i % 3 == 0) for i in range(18)]
STONES = [(i * 6.7 % 31 + 1.3, 22.4 + (i * 5 % 4) * 0.7, 0.22 + (i * 2 % 3) * 0.1) for i in range(6)]
RIPPLES = [(i * 4.3 % 29, LAKE_TOP + 0.5 + (i * 7 % 6) * 0.55, 0.6 + (i * 3 % 4) * 0.4) for i in range(12)]


def _scroll(base: float, travelled: float, period: float) -> float:
    return (base - travelled) % period - (period - SIDE) / 2


# The ink of each thing on the field Canvas: one character per part.
MOOSE_CHARS = {"body": "B", "back": "B", "muzzle": "B", "leg": "L", "hoof": "L", "nose": "p",
               "antler": "A", "eye": "e", "dead": "X"}
OBSTACLE_CHARS = {"needles": "K", "shade": "k", "trunk": "t", "bark": "P", "roof": "j", "log": "O",
                  "ring": "P", "bug": "D", "wing": "w", "sting": "D", "loon": "u", "head": "j",
                  "spots": "u", "red": "q"}


def draw_moose(pen, s: Unit, ink: dict):
    """The moose, facing right: its long legs running (tucked in the air), its shoulder hump,
    long nose and bell, and broad antlers; ducked, it lowers its head and lays them back."""
    feet, frame = get(s, "feet"), get(s, "frame")
    x = HOP_X
    eye = ink["dead"] if get(s, "crash") > 0 else ink["eye"]
    if get(s, "duck") and not airborne(s):
        t = feet - DUCK_H
        for lx in (0.25, 0.45, 1.15, 1.35):                                 # bent legs
            pen.rect(x + lx, t + 0.65, x + lx + 0.13, feet - 0.08, ink["leg"])
            pen.rect(x + lx - 0.02, feet - 0.08, x + lx + 0.15, feet, ink["hoof"])
        pen.disc(x + 0.35, t + 0.42, 0.3, ink["body"])                     # rump
        pen.rect(x + 0.3, t + 0.15, x + 1.45, t + 0.72, ink["body"])
        pen.disc(x + 1.3, t + 0.35, 0.3, ink["body"])                      # shoulder hump
        pen.rect(x + 0.4, t + 0.13, x + 1.3, t + 0.23, ink["back"])
        pen.rect(x + 1.45, t + 0.3, x + 1.85, t + 0.62, ink["body"])       # neck, low and forward
        pen.rect(x + 1.75, t + 0.38, x + 2.1, t + 0.68, ink["body"])       # head
        pen.rect(x + 1.95, t + 0.48, x + 2.38, t + 0.8, ink["muzzle"])
        pen.disc(x + 2.3, t + 0.6, 0.05, ink["nose"])
        pen.rect(x + 1.75, t + 0.66, x + 1.85, t + 0.92, ink["body"])      # the bell
        pen.rect(x + 1.15, t + 0.04, x + 1.8, t + 0.15, ink["antler"])     # antlers laid back
        for tx in (1.15, 1.32, 1.49):
            pen.rect(x + tx, t - 0.06, x + tx + 0.06, t + 0.06, ink["antler"])
        pen.disc(x + 1.98, t + 0.47, 0.055, eye)
        return
    t = feet - STAND_H
    if airborne(s):                                                         # legs tucked up
        lifts, spread = (0.32,) * 4, 0.08
    else:                                                                   # a trotting step
        lifts, spread = ((0.0, 0.2, 0.2, 0.0) if frame % 6 < 3 else (0.2, 0.0, 0.0, 0.2)), 0.0
    for lx, lift, sx in zip((0.2, 0.42, 1.0, 1.22), lifts, (-spread, -spread, spread, spread)):
        pen.rect(x + lx + sx, t + 1.05, x + lx + sx + 0.13, feet - lift - 0.08, ink["leg"])
        pen.rect(x + lx + sx - 0.02, feet - lift - 0.08, x + lx + sx + 0.15, feet - lift, ink["hoof"])
    pen.disc(x + 0.32, t + 0.85, 0.3, ink["body"])                         # rump
    pen.rect(x + 0.3, t + 0.58, x + 1.25, t + 1.15, ink["body"])
    pen.disc(x + 1.08, t + 0.7, 0.34, ink["body"])                         # the shoulder hump
    pen.rect(x + 0.35, t + 0.56, x + 1.0, t + 0.66, ink["back"])
    pen.rect(x + 0.0, t + 0.62, x + 0.1, t + 0.78, ink["body"])            # tail
    pen.rect(x + 1.2, t + 0.45, x + 1.48, t + 0.9, ink["body"])            # neck
    pen.rect(x + 1.32, t + 0.36, x + 1.66, t + 0.66, ink["body"])          # head
    pen.rect(x + 1.5, t + 0.44, x + 1.9, t + 0.82, ink["muzzle"])          # the long, drooping nose
    pen.disc(x + 1.83, t + 0.62, 0.06, ink["nose"])
    pen.rect(x + 1.34, t + 0.66, x + 1.46, t + 1.02, ink["body"])          # the bell
    pen.rect(x + 0.78, t + 0.18, x + 1.42, t + 0.34, ink["antler"])        # the palm of the antlers
    pen.rect(x + 1.26, t + 0.3, x + 1.36, t + 0.4, ink["antler"])
    for tx in (0.78, 0.94, 1.1, 1.26):
        pen.rect(x + tx, t - 0.08, x + tx + 0.09, t + 0.2, ink["antler"])
    pen.disc(x + 1.5, t + 0.48, 0.07, eye)


def draw_spruce(pen, x: float, width: float, height: float, ink: dict):
    """A spruce: a short trunk, then tiers of branches narrowing to the tip, shaded on the right."""
    trunk, steps = height * 0.14, 9
    crown = height - trunk
    pen.rect(x + width * 0.42, GROUND - trunk - 0.05, x + width * 0.58, GROUND, ink["trunk"])
    for k in range(steps):
        w = width * (1 - k / steps) * (1 - 0.2 * (k % 3))
        x0 = x + (width - w) / 2
        y0, y1 = GROUND - trunk - crown * (k + 1) / steps, GROUND - trunk - crown * k / steps
        pen.rect(x0, y0, x0 + w, y1, ink["needles"])
        pen.rect(x0 + w * 0.55, y0, x0 + w, y1, ink["shade"])
    pen.rect(x + width * 0.46, GROUND - height, x + width * 0.54, GROUND - height + crown / steps, ink["needles"])


def draw_woodpile(pen, x: float, width: float, height: float, ink: dict):
    """A stack of birch logs under a little roof, their cut ends towards us."""
    pen.rect(x, GROUND - height + 0.12, x + width, GROUND, ink["bark"])
    pen.rect(x - 0.05, GROUND - height, x + width + 0.05, GROUND - height + 0.14, ink["roof"])
    r = 0.2
    for row in range(3):
        y = GROUND - 0.22 - row * 0.41
        for c in range(6):
            cx = x + 0.24 + (0.21 if row % 2 else 0.0) + c * 0.44
            if cx + r <= x + width:
                pen.disc(cx, y, r, ink["log"])
                pen.disc(cx, y, r * 0.35, ink["ring"])


def draw_mosquito(pen, cx: float, cy: float, frame: int, ink: dict):
    """A (giant) mosquito flying left: its sting first, legs dangling, wings a blur."""
    pen.rect(cx - 0.8, cy + 0.0, cx - 0.4, cy + 0.07, ink["sting"])
    for lx, tilt in ((-0.22, -0.12), (-0.04, 0.0), (0.14, 0.12)):
        pen.rect(cx + lx, cy + 0.15, cx + lx + 0.05, cy + 0.42, ink["bug"])
        pen.rect(cx + lx + tilt, cy + 0.4, cx + lx + tilt + 0.05, cy + 0.55, ink["bug"])
    pen.disc(cx + 0.38, cy + 0.08, 0.26, ink["bug"], ry=0.17)              # the striped abdomen
    pen.disc(cx + 0.66, cy + 0.14, 0.17, ink["bug"], ry=0.12)
    pen.rect(cx + 0.33, cy - 0.06, cx + 0.38, cy + 0.24, ink["wing"])
    pen.rect(cx + 0.56, cy + 0.03, cx + 0.6, cy + 0.25, ink["wing"])
    pen.disc(cx, cy - 0.02, 0.27, ink["bug"])
    pen.disc(cx - 0.33, cy, 0.16, ink["bug"])
    pen.disc(cx - 0.37, cy - 0.04, 0.06, ink["red"])
    if frame % 4 < 2:
        pen.disc(cx + 0.2, cy - 0.45, 0.42, ink["wing"], ry=0.16)
    else:
        pen.disc(cx + 0.35, cy - 0.2, 0.45, ink["wing"], ry=0.1)


def draw_loon(pen, cx: float, cy: float, frame: int, ink: dict):
    """A black-throated loon flying left: neck stretched out, red eye, wings beating."""
    up = frame % 8 < 4
    wing = (cy - 0.62, cy - 0.06) if up else (cy + 0.04, cy + 0.52)
    pen.rect(cx - 0.12, wing[0], cx + 0.42, wing[1], ink["head"])
    for k in range(3):                                                     # its white-chequered wings
        sy = wing[0] + 0.08 + k * (wing[1] - wing[0] - 0.12) / 3
        for j in range(3):
            pen.rect(cx - 0.06 + 0.16 * j, sy, cx + 0.02 + 0.16 * j, sy + 0.07, ink["spots"])
    pen.disc(cx + 0.18, cy, 0.4, ink["head"], ry=0.24)                     # body: dark above
    pen.disc(cx + 0.18, cy + 0.08, 0.36, ink["loon"], ry=0.14)             # white below
    pen.disc(cx + 0.62, cy + 0.02, 0.2, ink["head"], ry=0.12)              # tail end
    pen.rect(cx - 0.55, cy - 0.1, cx - 0.05, cy + 0.07, ink["head"])       # neck
    pen.rect(cx - 0.48, cy - 0.06, cx - 0.12, cy - 0.03, ink["spots"])     # its white stripes
    pen.rect(cx - 0.48, cy + 0.01, cx - 0.12, cy + 0.03, ink["spots"])
    pen.disc(cx - 0.66, cy - 0.06, 0.18, ink["head"])
    pen.rect(cx - 1.02, cy - 0.04, cx - 0.76, cy + 0.03, ink["head"])      # the dagger bill
    pen.disc(cx - 0.7, cy - 0.1, 0.05, ink["red"])


def draw_obstacle(pen, x: float, kind: int, frame: int, ink: dict):
    w, top, bottom = BOXES[kind]
    if kind in (SAPLING, SPRUCE):
        draw_spruce(pen, x, w, top, ink)
    elif kind == WOODPILE:
        draw_woodpile(pen, x, w, top, ink)
    elif kind == MOSQUITO:
        draw_mosquito(pen, x + w / 2, GROUND - (top + bottom) / 2, frame, ink)
    else:
        draw_loon(pen, x + w / 2, GROUND - (top + bottom) / 2, frame, ink)


DAY = 1200                                             # units run in a whole day and night
STARS = [((i * 7.3) % 24 + 0.5, (i * 3.7) % 13 + 0.5) for i in range(40)]


def time_of_day(points: int) -> tuple:
    """(how far through the day 0-1, is it night): day, then dusk, night and dawn."""
    phase = points % DAY / DAY
    return phase, 0.55 <= phase < 0.92


def sun_at(phase: float) -> tuple:
    """(x, y, low) of the sun by day, (x, y, None) of the moon by night."""
    if 0.55 <= phase < 0.92:
        arc = (phase - 0.55) / 0.37
        return 22 - 20 * arc, 7 - 4.5 * math.sin(math.pi * arc), None
    arc = (phase + 0.08) % 1 / 0.63                      # the sun's day: dawn 0.92 to dusk 0.55
    return 22 - 20 * arc, 9.5 - 7.5 * math.sin(math.pi * min(1, arc)), arc < 0.12 or arc > 0.88


def draw_sky(canvas: Canvas, points: int):
    """The sun crossing the sky by day, low and red at dusk and dawn; the moon, stars and the
    northern lights by night."""
    phase, night = time_of_day(points)
    x, y, low = sun_at(phase)
    if night:
        for i in range(24):                              # the northern lights: a waving curtain
            ax = i + 0.5
            ay = 2.5 + 1.0 * math.sin(ax * 0.35 + points * 0.02)
            canvas.rect(ax - 0.5, ay, ax + 0.5, ay + 1.6 + 0.6 * math.sin(ax * 0.5 + points * 0.01), "n")
        for i, (sx, sy) in enumerate(STARS):
            if (i * 13 + points // 25) % 9:              # they twinkle
                canvas.disc(sx, sy, 0.09, "s")
        canvas.disc(x, y, 0.9, "M")
        canvas.disc(x + 0.35, y - 0.2, 0.7, " ")         # a crescent
        return
    canvas.disc(x, y, 1.0, "R" if low else "S")


def draw_field(s: Unit, o: Unit) -> Unit:
    """One frame: a depth-10 Unit of 3125 x 3125 cells."""
    canvas = Canvas(BACKGROUND)
    travelled = get(s, "dist") / SCALE
    draw_sky(canvas, score(s))
    cloud = "C" if time_of_day(score(s))[1] else "c"
    for cx, cy, size in CLOUDS:                          # clouds: a twelfth of the speed
        x = _scroll(cx, travelled / 12, 36.0)
        for dx, dy, r in ((0, 0, 0.6), (0.6, -0.25, 0.55), (1.15, 0.05, 0.45), (-0.55, 0.1, 0.4)):
            canvas.disc(x + dx * size, cy + dy * size, r * size, cloud)
    draw_shore(canvas, get(s, "dist") // 5)              # the far shore: a fifth
    for rx, ry, length in RIPPLES:                       # the lake: a third
        x = _scroll(rx, travelled / 3, 29.0)
        canvas.rect(x, ry, x + length, ry + 0.08, "~")
    for bx, by, size in STONES:                          # the near shore: the moose's speed
        x = _scroll(bx, travelled, 31.0)
        canvas.disc(x, by, size, "o")
    for bx, by, size, blue in BERRIES:
        canvas.disc(_scroll(bx, travelled, 31.0), by, size, "b" if blue else "g")
    frame = get(s, "frame")
    for _, x, kind in obstacles(o):
        draw_obstacle(canvas, x, kind, frame, OBSTACLE_CHARS)
    draw_moose(canvas, s, MOOSE_CHARS)
    return canvas.unit()


STYLE = {"B": ("██", "yellow", False), "L": ("▌▌", "yellow", False), "A": ("╨╨", "white", True),
         "e": ("● ", "white", True), "X": ("✕ ", "red", True), "p": ("▪ ", "white", False),
         "K": ("▲▲", "green", False), "k": ("▲▲", "green", True), "t": ("▐▌", "yellow", False),
         "P": ("▓▓", "red", False), "O": ("◎◎", "yellow", True), "j": ("██", "blue", False),
         "D": ("◆◆", "white", False), "w": ("▔▔", "cyan", False), "u": ("◆◆", "white", True),
         "q": ("• ", "red", True), "h": ("▓▓", "green", False), "r": ("▒▒", "cyan", False),
         "H": ("██", "red", True), "W": ("░░", "blue", False), "~": ("~~", "cyan", False),
         "G": ("▔▔", "yellow", False), "m": ("  ", None, False), "g": ("• ", "red", True),
         "b": ("• ", "blue", True), "o": ("● ", "white", False), "n": ("░░", "green", True),
         "c": ("▒▒", "white", False), "C": ("░░", "blue", False), "S": ("██", "yellow", True),
         "R": ("██", "red", True), "M": ("██", "white", True), "s": ("· ", "white", False)}
TERMINAL = {"priority": " mWrhnscC~SRMHGobgwjDuqtPOKkLApBeX",
            "minimum": {"h": 0.3, "r": 0.3, "~": 0.05, "c": 0.3, "C": 0.3, "n": 0.3, "g": 0.02, "b": 0.02,
                        "o": 0.05},
            "points": "s"}                                                                  # see field_rows
PIXELS = {"B": ("yellow", False, True), "L": ("white", False, True), "A": ("white", True, False),
          "e": ("white", True, False), "X": ("red", True, False), "p": ("blue", False, True),
          "K": ("green", False, True), "k": ("green", False, False), "t": ("red", False, True),
          "P": ("red", False, True), "O": ("yellow", True, False), "j": ("blue", False, True),
          "D": ("white", False, True), "w": ("cyan", False, False), "u": ("white", True, False),
          "q": ("red", True, False), "h": ("green", False, True), "r": ("cyan", False, True),
          "H": ("red", False, False), "W": ("blue", False, True), "~": ("cyan", False, False),
          "G": ("yellow", False, False), "m": ("green", False, True), "g": ("red", True, False),
          "b": ("blue", True, False), "o": ("white", False, True), "n": ("green", True, False),
          "c": ("white", False, True), "C": ("blue", False, True), "S": ("yellow", True, False),
          "R": ("red", False, False), "M": ("white", True, False), "s": ("white", False, False)}


def style(ch: str, x: int, y: int):
    return STYLE.get(ch, (ch * 2, None, False))


NAMES = {SAPLING: "sapling", SPRUCE: "spruce", WOODPILE: "woodpile", MOSQUITO: "mosquito (hop)",
         LOON: "loon (duck)"}


def obstacle_lines(o: Unit) -> list:
    lines = [f"obstacles Unit · {OBSTACLES.size} cells", " slot  x       kind"]
    for i in range(SLOTS):
        kind = OBSTACLES.get(o, f"kind{i}")
        x = OBSTACLES.get(o, f"x{i}") / SCALE - OFFSET
        lines.append(f"  {i}    {x:6.2f}  {NAMES[kind]}" if kind else f"  {i}    ·")
    return lines


def coming(points: int) -> str:
    return "spruces" if points < MOSQUITOES_FROM else "+ mosquitoes" if points < LOONS_FROM else "+ loons"


def unit_view(s: Unit, o: Unit) -> list:
    show = get(s, "show")
    if show == 1:
        return unit_lines(s, STATE.size, f"state Unit · {STATE.size} cells")
    return obstacle_lines(o) if show == 2 else []


def draw(scr, game: tuple):
    s, o, records = game
    border = "blue"
    if get(s, "crash") and get(s, "crash") // 4 % 2 == 0:
        border = "red"
    elif get(s, "flash") and get(s, "flash") // 4 % 2 == 0:
        border = "green"
    scr.field(draw_field(s, o), style, border=border, colours=PIXELS, terminal=TERMINAL)
    screen, points = get(s, "screen"), score(s)
    x = PANEL
    scr.put(0, x, "U N I T   H O P P E R", "yellow", True)
    scr.put(1, x, "a moose by a Finnish lake", "green", dim=True)
    scr.big(2, x, f"{min(points, 9999):04d}", "green")
    if points > 9999:
        scr.put(7, x, f"{points} units run", "green", True)
    speed = speed_for(s)
    bar = 1 + round((speed - MIN_SPEED) / (MAX_SPEED - MIN_SPEED) * 15)
    scr.put(8, x, "speed " + "█" * bar + "░" * (16 - bar), "red" if bar > 11 else "yellow")
    record = RECORDS.get(records, "hopper_best")
    scr.put(9, x, f"record {record}", "green")
    scr.put(10, x, f"now: {coming(points)}", None, dim=True)
    scr.put(12, x, "space ↑ W  jump", "blue")
    scr.put(13, x, "↓ S        duck / drop", "blue")
    scr.put(14, x, "P pause  U units  Q menu", "blue")
    for i, line in enumerate(unit_view(s, o)[:SIDE - 14]):
        scr.put(16 + i, x, line, "cyan" if i == 0 else None)

    new_best = ["", "NEW RECORD!"] if get(s, "new_best") else []
    if screen == TITLE:
        best = f"record {record}" if record else "no record yet"
        scr.dialog(6, "U N I T   H O P P E R", ["space play", "C     watch the moose", "Q     quit", "",
                                                best])
    elif screen == PAUSED:
        scr.dialog(8, "PAUSED", ["P     continue", "Q     menu"])
    elif screen == OVER:
        scr.dialog(6, "KOPS!", [f"the moose ran {points}", *new_best, "", "space run again", "Q     menu"], "red")


# ---------------------------------------------------------------------------
# The unipixel screen: the same lake, drawn straight onto the grid in full colour
# ---------------------------------------------------------------------------

SKY = [(0.00, (64, 124, 196), (168, 206, 232)), (0.46, (64, 124, 196), (168, 206, 232)),   # day
       (0.55, (48, 44, 104), (244, 140, 84)),                                               # dusk
       (0.64, (6, 9, 26), (18, 28, 58)), (0.86, (6, 9, 26), (18, 28, 58)),                  # night
       (0.93, (70, 74, 140), (250, 170, 140)),                                              # dawn
       (0.98, (64, 124, 196), (168, 206, 232)), (1.00, (64, 124, 196), (168, 206, 232))]


def _keyframes(phase: float, frames: list) -> tuple:
    for (pa, *a), (pb, *b) in zip(frames, frames[1:]):
        if pa <= phase <= pb:
            t = (phase - pa) / max(1e-9, pb - pa)
            return tuple(np.array(va, np.float32) + t * (np.array(vb, np.float32) - np.array(va, np.float32))
                         for va, vb in zip(a, b))
    return tuple(np.array(v, np.float32) for v in frames[-1][1:])


def daylight(phase: float) -> float:
    """1 by day, 0.38 by night, in between at dusk and dawn."""
    return float(np.interp(phase, [0, 0.47, 0.62, 0.87, 0.96, 1], [1, 1, 0.38, 0.38, 1, 1]))


def _mix(a, b, t: float) -> np.ndarray:
    a = np.asarray(a, np.float32)
    return a + (np.asarray(b, np.float32) - a) * t


MOOSE_RGB = {"body": (132, 88, 54), "back": (176, 124, 78), "muzzle": (100, 66, 42), "leg": (204, 188, 160),
             "hoof": (46, 36, 30), "nose": (26, 20, 18), "antler": (226, 206, 168), "eye": (20, 14, 10),
             "dead": (240, 60, 60)}
OBSTACLE_RGB = {"needles": (34, 92, 52), "shade": (22, 64, 38), "trunk": (92, 62, 40), "bark": (66, 48, 36),
                "roof": (70, 56, 50), "log": (236, 204, 150), "ring": (184, 132, 84), "bug": (60, 56, 52),
                "wing": (210, 228, 240), "sting": (40, 36, 34), "loon": (236, 238, 240), "head": (24, 26, 30),
                "spots": (240, 242, 246), "red": (220, 40, 40)}


def pixels(fr, game: tuple):
    """The game on the unipixel grid, in full colour: the shore across the whole screen (the
    lower part of the field, with the sky drawn into what is left above it), and the score and
    hints over it, as on Unit Kart's screen."""
    s, o, records = game
    u = fr.cols / SIDE                                        # unipixels a game unit
    view = SIDE - fr.rows / u                                 # the field's top row on screen
    pen = fr.plane(0, -view * u, u)
    points, frame = score(s), get(s, "frame")
    travelled = get(s, "dist") / SCALE
    phase, night = time_of_day(points)
    light = daylight(phase)
    top, horizon = _keyframes(phase, SKY)
    shade = _mix((14, 22, 60), (255, 255, 255), light)     # what light falls on the land

    def lit(rgb):
        return tuple(np.asarray(rgb, np.float32) * shade / 255)

    def sky_y(y):                                            # the field's sky, fitted into the view
        return view + 0.4 + y * (LAKE_TOP - 2.6 - view) / 13.0

    # the sky
    pen.gradient(0, view, SIDE, LAKE_TOP, top, horizon)
    dark = max(0.0, min(1.0, (0.8 - light) / 0.4))
    sx, sy, low = sun_at(phase)
    sy = sky_y(sy)
    if low is None:                                         # the moon, a crescent
        pen.disc(sx, sy, 1.5, (200, 210, 255), 0.12)
        pen.disc(sx, sy, 0.9, (240, 238, 214))
        pen.disc(sx + 0.35, sy - 0.2, 0.7, tuple(_mix(top, horizon, (sy - view) / (LAKE_TOP - view))))
    else:
        glow = (255, 150, 80) if low else (255, 240, 180)
        pen.disc(sx, sy, 2.0, glow, 0.18)
        pen.disc(sx, sy, 1.4, glow, 0.3)
        pen.disc(sx, sy, 1.0, (255, 140, 70) if low else (255, 244, 200))
    if dark > 0:                                             # (over the moon: see-through)
        _aurora(fr, u, view, sky_y, points, dark)
        for i, (stx, sty) in enumerate(STARS):
            if (i * 13 + points // 25) % 9:
                pen.rect(stx, sky_y(sty), stx + 1 / u, sky_y(sty) + 1 / u, (255, 255, 240), dark)
    cloud = _mix(_mix((255, 255, 255), horizon, 0.35), (40, 48, 80), 1 - light)
    for cx, cy, size in CLOUDS:
        x = _scroll(cx, travelled / 12, 36.0)
        for dx, dy, r in ((0, 0, 0.6), (0.6, -0.25, 0.55), (1.15, 0.05, 0.45), (-0.55, 0.1, 0.4)):
            pen.disc(x + dx * size, sky_y(cy + dy * size), r * size, tuple(cloud), 0.85)

    # the far shore and the lake
    cols = np.arange(fr.cols)
    h = forest_height((cols + 0.5) / u + travelled / 5)

    def rows(y0, y1):                                        # screen rows from y0 to y1 (game units)
        a, b = max(0, int((y0 - view) * u)), min(fr.rows, int(np.ceil((y1 - view) * u)))
        return a, (np.arange(a, b) + 0.5)[:, None] / u + view

    ra, ys = rows(LAKE_TOP - 3.0, LAKE_TOP)
    forest = (ys >= LAKE_TOP - h[None, :]) & (ys < LAKE_TOP)
    tone = _mix((22, 52, 40), horizon, 0.28) * shade / 255
    depth = np.clip((ys - (LAKE_TOP - 3.0)) / 3.0, 0, 1)[..., None]
    fr.mask(0, ra, forest, np.broadcast_to(tone * (1.15 - 0.4 * depth), forest.shape + (3,)))
    water_top = _mix(horizon, (24, 60, 92), 0.45) * (0.5 + 0.5 * light)
    water_low = _mix(top, (10, 26, 46), 0.6)
    pen.gradient(0, LAKE_TOP, SIDE, GROUND, tuple(water_top), tuple(water_low))
    wa, ys = rows(LAKE_TOP, GROUND)
    shimmer = ((np.arange(len(ys)) + frame // 4) % 4 != 0)[:, None]
    mirror = (ys >= LAKE_TOP) & (ys < LAKE_TOP + 0.7 * h[None, :]) & shimmer
    fr.mask(0, wa, mirror, tuple(_mix(tone, water_top, 0.4)))
    cabin = (CABIN_X - travelled / 5) % FOREST_PERIOD
    if cabin > SIDE + 2:
        cabin -= FOREST_PERIOD
    if -3 < cabin < SIDE + 2:
        _cabin(pen, cabin, lit, night, points)
    ripple = tuple(_mix(water_top, horizon, 0.7))
    for rx, ry, length in RIPPLES:
        x = _scroll(rx, travelled / 3, 29.0)
        pen.rect(x, ry, x + length, ry + 1 / u, ripple, 0.7)
    glint = (255, 170, 100) if low else (255, 246, 210) if low is not None else (230, 230, 210)
    for k in range(6):                                       # the sun's (or moon's) path on the water
        y = LAKE_TOP + 0.35 + k * 0.6
        w = 0.3 + 0.22 * k + 0.15 * math.sin(frame * 0.4 + k)
        pen.rect(sx - w / 2, y, sx + w / 2, y + 1 / u, glint, 0.75)

    # the near shore
    pen.rect(0, GROUND - 0.06, SIDE, GROUND + 0.2, lit((196, 176, 128)))
    pen.gradient(0, GROUND + 0.2, SIDE, SIDE, lit((70, 96, 48)), lit((34, 48, 28)))
    for bx, by, size in STONES:
        x = _scroll(bx, travelled, 31.0)
        pen.disc(x, by, size, lit((128, 128, 132)), ry=size * 0.7)
        pen.disc(x - size * 0.3, by - size * 0.25, size * 0.35, lit((176, 176, 180)))
    for bx, by, size, blue in BERRIES:
        x = _scroll(bx, travelled, 31.0)
        pen.rect(x - 0.25, by - 0.05, x + 0.3, by + 0.03, lit((56, 112, 52)))          # leaves
        pen.disc(x, by - 0.12, max(size, 0.75 / u), lit((60, 70, 170) if blue else (214, 30, 46)))

    # what stands in the way, and the moose: each drawn apart, then laid on with an outline
    ink = {k: lit(v) for k, v in OBSTACLE_RGB.items()}
    ink["red"] = OBSTACLE_RGB["red"]
    for _, x, kind in obstacles(o):
        sprite = fr.layer()
        draw_obstacle(pen.on(sprite), x, kind, frame, ink)
        fr.stamp(sprite)
    moose = {k: lit(v) for k, v in MOOSE_RGB.items()}
    moose["dead"] = MOOSE_RGB["dead"]
    sprite = fr.layer()
    draw_moose(pen.on(sprite), s, moose)
    fr.stamp(sprite)

    if get(s, "crash") and get(s, "crash") // 4 % 2 == 0:
        fr.frame(0, 0, fr.cols, fr.rows, RED, 2)
    elif get(s, "flash") and get(s, "flash") // 4 % 2 == 0:
        fr.frame(0, 0, fr.cols, fr.rows, GREEN, 2)
    _hud(fr, s, o, records)
    _dialogs(fr, 0, fr.cols, fr.rows // 5, s, records)


def _aurora(fr, u, view, sky_y, points, strength):
    """The northern lights: a curtain waving across the sky, green below, violet at its top."""
    ax = (np.arange(fr.cols) + 0.5) / u
    top = 1.8 + 1.1 * np.sin(ax * 0.35 + points * 0.02) + 0.5 * np.sin(ax * 0.9 - points * 0.035)
    length = 2.6 + 1.0 * np.sin(ax * 0.5 + points * 0.01)
    a, b = sky_y(top), sky_y(top + length)
    ys = (np.arange(int((sky_y(9) - view) * u)) + 0.5)[:, None] / u + view
    t = (ys - a[None, :]) / (b - a)[None, :]
    for lo, hi, rgb, alpha in ((0.0, 0.35, (170, 90, 220), 0.35), (0.35, 0.8, (70, 230, 150), 0.5),
                               (0.8, 1.0, (60, 200, 140), 0.25)):
        fr.mask(0, 0, (t >= lo) & (t < hi), rgb, alpha * strength)


def _cabin(pen, x, lit, night, points):
    """The red sauna cabin on the far shore, with its jetty and a wisp of smoke."""
    y = LAKE_TOP
    pen.rect(x + 0.35, y - 0.02, x + 0.6, y + 0.9, lit((120, 92, 60)))                # the jetty
    pen.rect(x, y - 0.75, x + CABIN_W, y, lit((150, 38, 30)))
    pen.rect(x, y - 0.75, x + 0.08, y, lit((236, 232, 220)))                           # white corners
    pen.rect(x + CABIN_W - 0.08, y - 0.75, x + CABIN_W, y, lit((236, 232, 220)))
    pen.poly([(x - 0.12, y - 0.72), (x + CABIN_W / 2, y - 1.12), (x + CABIN_W + 0.12, y - 0.72)], lit((52, 44, 42)))
    pen.rect(x + 0.95, y - 1.2, x + 1.08, y - 0.9, lit((70, 60, 58)))                  # the chimney
    window = (255, 210, 120) if night else lit((180, 210, 230))
    pen.rect(x + 0.45, y - 0.5, x + 0.75, y - 0.25, window)
    pen.rect(x, y + 0.02, x + CABIN_W, y + 0.6, lit((150, 38, 30)), 0.35)              # its reflection
    for k in range(4):                                                                  # sauna smoke
        t = (points * 0.05 + k * 0.25) % 1.0
        pen.disc(x + 1.02 + t * 0.8, y - 1.3 - t * 1.6, 0.12 + t * 0.25, (200, 200, 210), 0.45 * (1 - t))




def _hud(fr, s, o, records):
    """The score and speed at the top right, the title, record and what is coming at the top left,
    the keys along the bottom, and (U) the Units at the left: text on dark see-through panels."""
    points = score(s)
    size = 3
    digits = f"{min(points, 99999):04d}"
    w = fr.text_width(digits, size)
    fr.rect(fr.cols - w - 8, 2, fr.cols - 2, 31, (8, 10, 20), 0.55)
    fr.text(fr.cols - w - 5, 5, digits, GREEN, size, shadow=(0, 30, 10))
    share = (speed_for(s) - MIN_SPEED) / (MAX_SPEED - MIN_SPEED)
    fr.rect(fr.cols - w - 5, 24, fr.cols - 5, 27, (40, 46, 64))
    fr.rect(fr.cols - w - 5, 24, fr.cols - w - 5 + max(2, w * share), 27, RED if share > 0.7 else YELLOW)
    record = RECORDS.get(records, "hopper_best")
    lines = [("UNIT HOPPER", YELLOW), ("HIRVI JÄRVELLÄ", GREEN), (f"RECORD {record}", TEXT),
             (f"NOW: {coming(points)}", DIM_TEXT)]
    width = max(fr.text_width(t) for t, _ in lines)
    fr.rect(2, 2, width + 8, 7 * len(lines) + 5, (8, 10, 20), 0.55)
    for i, (text, colour) in enumerate(lines):
        fr.text(5, 5 + 7 * i, text, colour)
    keys = "SPACE W JUMP · S DUCK · P PAUSE · U UNITS · Q MENU"
    fr.text(4, fr.rows - 7, keys[:max(0, (fr.cols - 8) // 4)], (150, 170, 140))
    lines = unit_view(s, o)
    if lines:
        chars = (fr.cols * 2 // 3) // 4
        y0 = 7 * 4 + 10
        fr.rect(2, y0 - 3, chars * 4 + 6, min(fr.rows - 10, y0 + 7 * len(lines)), (8, 10, 20), 0.8)
        for i, line in enumerate(lines):
            if y0 + 7 * i + 5 > fr.rows - 10:
                break
            fr.text(5, y0 + 7 * i, line[:chars], CYAN if i == 0 else TEXT)


def _dialogs(fr, x0, x1, y, s, records):
    screen, points = get(s, "screen"), score(s)
    record = RECORDS.get(records, "hopper_best")
    if screen == TITLE:
        fr.dialog(x0, x1, y, "UNIT HOPPER", ["A MOOSE BY A FINNISH LAKE", "", "SPACE  RUN", "C  WATCH THE MOOSE",
                                             "Q  QUIT", "", f"RECORD {record}" if record else "NO RECORD YET"])
    elif screen == PAUSED:
        fr.dialog(x0, x1, y, "PAUSED", ["P  CONTINUE", "Q  MENU"])
    elif screen == OVER:
        best = ["", "NEW RECORD!"] if get(s, "new_best") else []
        fr.dialog(x0, x1, y, "KOPS!", [f"THE MOOSE RAN {points}", *best, "", "SPACE  RUN AGAIN", "Q  MENU"], RED)


# ---------------------------------------------------------------------------

def demo(frames: int, every: int) -> Unit:
    """The computer plays without curses, printing every `every`th frame."""
    s, o, _ = new_game(None, auto=True)
    for frame in range(frames):
        s, o = physics(computer(s, o), o)
        if frame % every == 0:
            rows = field_rows(draw_field(s, o), **TERMINAL)
            print("\n".join("".join(c * 2 for c in row) for row in rows))
            print(f"frame {frame}  score {score(s)}  speed {speed_for(s):.2f}\n")
        if get(s, "screen") != PLAYING:
            break
    print(f"{'bonk' if get(s, 'screen') == OVER else 'stopped'} after {frame + 1} frames: score {score(s)}")
    return s


def cli():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--demo", type=int, nargs="?", const=9000, metavar="FRAMES",
                   help="the computer plays, printed")
    p.add_argument("--every", type=int, default=1500, help="with --demo: print every Nth frame")
    p.add_argument("--fps", type=float, default=FPS)
    args = p.parse_args()
    if args.demo:
        demo(args.demo, args.every)
    else:
        run(new_game(load_records(), True, screen=TITLE), tick, draw, args.fps)


if __name__ == "__main__":
    cli()
