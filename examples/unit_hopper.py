"""Unit Hopper: a little cube runs across an endless plain, hopping crystals and ducking drones.

The game for when the network is down: one key to jump, one to duck, and the plain keeps
getting faster. Everything is a Unit:

* The **field** is a depth-10 Unit of 3125 x 3125 cells (see unitgame.py), drawn fresh every
  frame: hills drifting slowly behind, clouds slower still, the ground and its pebbles moving
  at the hopper's speed.
* The **game state** is one Unit of typed cells: the hopper's height as a cell coordinate, its
  vertical speed as a signed cell, the distance run as ten base-5 digits (in field cells, so
  1/125 of a game unit), and the countdown to the next obstacle as six.
* The **obstacles** are a second Unit: four slots, each a position (six base-5 digits, in
  cells) and a kind (an int cell, 0 = empty slot).
* The **records** (the longest run) are the arcade's records Unit, saved between games.

The score is the distance run, in game units. The speed grows with it, from 0.32 to 0.62 game
units a frame; drones start flying after 150, and ducking ones (too high to hop into, too low
to stand under) after 350.

    python examples/unit_hopper.py             # menu: play, or watch the computer
    python examples/unit_hopper.py --demo      # the computer plays, printed frames

Keys: space, ↑ or W jumps (tap for a little hop, hold for a full one); ↓ or S ducks (in the
air: drops faster); P pauses, U shows the Units, Q goes back to the menu / quits.
"""
from __future__ import annotations

import argparse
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
DRONES_FROM, DUCKERS_FROM = 150, 350  # scores at which drones, and drones to duck under, appear
MILESTONE = 100                       # the border flashes every this many units
TITLE, PLAYING, PAUSED, OVER = range(4)

# Obstacle kinds: (width, top, bottom) in game units, bottom measured up from the ground.
CRYSTAL, TALL, CLUSTER, LOW_DRONE, HIGH_DRONE = 1, 2, 3, 4, 5
BOXES = {CRYSTAL: (0.9, 1.4, 0.0), TALL: (1.0, 2.2, 0.0), CLUSTER: (2.7, 1.5, 0.0),
         LOW_DRONE: (1.6, 1.6, 0.6),        # hop it: too low to duck under
         HIGH_DRONE: (1.6, 2.8, 1.7)}       # duck it: hits a standing hopper, clears a ducked one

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
    kinds, weights = [CRYSTAL, TALL, CLUSTER], [5, 3, 2]
    if points >= DRONES_FROM:
        kinds.append(LOW_DRONE)
        weights.append(2)
    if points >= DUCKERS_FROM:
        kinds.append(HIGH_DRONE)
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
    if kind == HIGH_DRONE:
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
# Drawing
# ---------------------------------------------------------------------------

def _background() -> np.ndarray:
    """What never moves: the ground line."""
    canvas = Canvas()
    canvas.rect(0, GROUND, SIDE, GROUND + 0.1, "G")
    return canvas.cells


BACKGROUND = _background()
HILL_TOP, HILL_PERIOD = 17.5, 2 * FINE                  # hills reach up to here; repeat this often (cells)


def _hills():
    """Rolling hills, repeating every HILL_PERIOD columns, as their filled cells listed column by
    column (twice round, so any window of FINE columns is one slice): each cell's Y_PART and
    column, and where each column's cells start."""
    ya, yb = round(HILL_TOP * SCALE), round(GROUND * SCALE)
    x = np.arange(HILL_PERIOD) / HILL_PERIOD * 2 * np.pi
    height = 1.3 + 0.9 * np.sin(2 * x) + 0.6 * np.sin(5 * x + 1) + 0.3 * np.sin(11 * x + 2)
    top = GROUND - np.clip(height, 0.2, GROUND - HILL_TOP)
    rows = (np.arange(ya, yb) + 0.5) / SCALE
    filled = np.tile(rows[:, None] >= top[None, :], 2)            # rows x (2 * HILL_PERIOD)
    column, row = np.nonzero(filled.T)                             # ordered by column
    starts = np.searchsorted(column, np.arange(2 * HILL_PERIOD + 1))
    return Y_PART[ya + row], column, starts


HILL_Y, HILL_COLUMN, HILL_START = _hills()


def draw_hills(canvas: Canvas, offset: int):
    """The hills seen from `offset` (in cells along the period)."""
    offset %= HILL_PERIOD
    a, b = HILL_START[offset], HILL_START[offset + FINE]
    canvas.cells[HILL_Y[a:b] + X_PART[HILL_COLUMN[a:b] - offset]] = ord("h")


CLOUDS = [(3.0, 4.0, 1.0), (14.0, 2.5, 0.8), (24.0, 6.0, 1.2), (31.0, 3.5, 0.9)]   # x, y, size
PEBBLES = [(i * 2.9 % 31, 21.5 + (i * 7 % 5) * 0.32, 0.15 + (i * 3 % 4) * 0.08) for i in range(14)]


def _scroll(base: float, travelled: float, period: float) -> float:
    return (base - travelled) % period - (period - SIDE) / 2


def draw_hopper(canvas: Canvas, s: Unit):
    feet, frame = get(s, "feet"), get(s, "frame")
    x = HOP_X
    crashed = get(s, "crash") > 0
    eye = "X" if crashed else "e"
    if get(s, "duck") and not airborne(s):              # flattened, antenna laid back
        top = feet - DUCK_H
        canvas.rect(x + 0.1, top + 0.15, x + DUCK_W, feet - 0.3, "B")
        canvas.rect(x + 0.3, top, x + DUCK_W - 0.2, top + 0.15, "B")
        canvas.rect(x - 0.55, top + 0.2, x + 0.1, top + 0.3, "A")
        canvas.disc(x - 0.6, top + 0.25, 0.14, "a")
        canvas.disc(x + DUCK_W - 0.45, top + 0.4, 0.17, eye)
        canvas.disc(x + DUCK_W - 0.4, top + 0.42, 0.07, "p")
        for leg in (0.4, 1.6):
            canvas.rect(x + leg, feet - 0.3, x + leg + 0.25, feet, "L")
        return
    top = feet - STAND_H
    canvas.rect(x + 0.05, top + 0.55, x + STAND_W - 0.05, top + 1.55, "B")     # body
    canvas.rect(x + 0.25, top + 0.4, x + STAND_W - 0.25, top + 0.55, "B")      # rounded top
    canvas.rect(x + 0.25, top + 1.55, x + STAND_W - 0.25, top + 1.65, "B")     # rounded bottom
    sway = 0.08 if frame % 8 < 4 else -0.08
    canvas.rect(x + 0.85, top, x + 0.95, top + 0.4, "A")                       # antenna
    canvas.disc(x + 0.9 + sway, top + 0.02, 0.13, "a")
    canvas.disc(x + 1.25, top + 0.9, 0.22, eye)
    if not crashed:
        canvas.disc(x + 1.32, top + 0.92, 0.09, "p")
    if airborne(s):                                     # legs tucked up
        lifts = (0.15, 0.15)
    else:                                               # a running step
        lifts = (0.0, 0.22) if frame % 6 < 3 else (0.22, 0.0)
    for leg, lift in zip((0.4, 1.15), lifts):
        canvas.rect(x + leg, top + 1.65, x + leg + 0.25, feet - lift, "L")


def draw_crystal(canvas: Canvas, x: float, width: float, height: float):
    """A crystal: stepped slices narrowing to a point, a lighter left face."""
    steps = 7
    for k in range(steps):
        w = width * (1 - k / (steps + 1))
        x0 = x + (width - w) / 2
        y0, y1 = GROUND - height * (k + 1) / steps, GROUND - height * k / steps
        canvas.rect(x0, y0, x0 + w, y1, "K")
        canvas.rect(x0, y0, x0 + w * 0.35, y1, "k")


def draw_obstacle(canvas: Canvas, x: float, kind: int, frame: int):
    w, top, bottom = BOXES[kind]
    if kind in (CRYSTAL, TALL):
        draw_crystal(canvas, x, w, top)
    elif kind == CLUSTER:
        draw_crystal(canvas, x, 0.8, 1.1)
        draw_crystal(canvas, x + 0.75, 1.0, top)
        draw_crystal(canvas, x + 1.8, 0.9, 1.25)
    else:                                               # a drone: a round body, flapping wings
        cx, cy = x + w / 2, GROUND - (top + bottom) / 2
        up = frame % 8 < 4
        wing_y = cy - 0.55 if up else cy - 0.05
        canvas.rect(cx - 0.8, wing_y, cx - 0.2, wing_y + 0.18, "w")
        canvas.rect(cx + 0.2, wing_y, cx + 0.8, wing_y + 0.18, "w")
        canvas.disc(cx, cy, 0.45, "D")
        canvas.disc(cx - 0.17, cy - 0.05, 0.13, "e")
        canvas.disc(cx - 0.2, cy - 0.04, 0.06, "p")


def draw_field(s: Unit, o: Unit) -> Unit:
    """One frame: a depth-10 Unit of 3125 x 3125 cells."""
    canvas = Canvas(BACKGROUND)
    travelled = get(s, "dist") / SCALE
    draw_hills(canvas, get(s, "dist") // 5)                               # hills: a fifth of the speed
    for cx, cy, size in CLOUDS:                         # clouds: a twelfth
        x = _scroll(cx, travelled / 12, 36.0)
        for dx, dy, r in ((0, 0, 0.6), (0.6, -0.25, 0.55), (1.15, 0.05, 0.45), (-0.55, 0.1, 0.4)):
            canvas.disc(x + dx * size, cy + dy * size, r * size, "c")
    for px, py, size in PEBBLES:
        x = _scroll(px, travelled, 31.0)
        canvas.rect(x, py, x + size * 2, py + size, "g")
    frame = get(s, "frame")
    for _, x, kind in obstacles(o):
        draw_obstacle(canvas, x, kind, frame)
    draw_hopper(canvas, s)
    return canvas.unit()


STYLE = {"B": ("██", "cyan", True), "L": ("▌▌", "cyan", False), "A": ("▕ ", "yellow", False),
         "a": ("● ", "yellow", True), "e": ("◉ ", "white", True), "X": ("✕ ", "red", True),
         "p": ("██", "cyan", True), "K": ("▲▲", "magenta", False), "k": ("▲▲", "magenta", True),
         "D": ("◆◆", "red", True), "w": ("▔▔", "yellow", False), "G": ("▔▔", "green", False),
         "g": ("▪ ", "yellow", False), "h": ("░░", "blue", False), "c": ("▒▒", "white", False)}
TERMINAL = {"priority": " hcgGwDKkLABaepX", "minimum": {"h": 0.5, "c": 0.3, "g": 0.02}}  # see field_rows
PIXELS = {"B": ("cyan", True, False), "L": ("cyan", False, False), "A": ("yellow", False, True),
          "a": ("yellow", True, False), "e": ("white", True, False), "X": ("red", True, False),
          "p": ("blue", False, True), "K": ("magenta", False, False), "k": ("magenta", True, False),
          "D": ("red", True, False), "w": ("yellow", False, False), "G": ("green", False, False),
          "g": ("yellow", False, True), "h": ("blue", False, True), "c": ("white", False, True)}


def style(ch: str, x: int, y: int):
    return STYLE.get(ch, (ch * 2, None, False))


def obstacle_lines(o: Unit) -> list:
    names = {CRYSTAL: "crystal", TALL: "tall crystal", CLUSTER: "cluster",
             LOW_DRONE: "drone (hop)", HIGH_DRONE: "drone (duck)"}
    lines = [f"obstacles Unit · {OBSTACLES.size} cells", " slot  x       kind"]
    for i in range(SLOTS):
        kind = OBSTACLES.get(o, f"kind{i}")
        x = OBSTACLES.get(o, f"x{i}") / SCALE - OFFSET
        lines.append(f"  {i}    {x:6.2f}  {names[kind]}" if kind else f"  {i}    ·")
    return lines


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
    scr.big(2, x, f"{min(points, 9999):04d}", "green")
    if points > 9999:
        scr.put(7, x, f"{points} units run", "green", True)
    speed = speed_for(s)
    bar = 1 + round((speed - MIN_SPEED) / (MAX_SPEED - MIN_SPEED) * 15)
    scr.put(8, x, "speed " + "█" * bar + "░" * (16 - bar), "red" if bar > 11 else "yellow")
    record = RECORDS.get(records, "hopper_best")
    scr.put(9, x, f"record {record}", "green")
    coming = "crystals" if points < DRONES_FROM else "+ drones" if points < DUCKERS_FROM else "+ ducking drones"
    scr.put(10, x, f"now: {coming}", None, dim=True)
    scr.put(12, x, "space ↑ W  jump", "blue")
    scr.put(13, x, "↓ S        duck / drop", "blue")
    scr.put(14, x, "P pause  U units  Q menu", "blue")
    show = get(s, "show")
    if show == 1:
        lines = unit_lines(s, STATE.size, f"state Unit · {STATE.size} cells")
    elif show == 2:
        lines = obstacle_lines(o)
    else:
        lines = []
    for i, line in enumerate(lines[:SIDE - 14]):
        scr.put(16 + i, x, line, "cyan" if i == 0 else None)

    new_best = ["", "NEW RECORD!"] if get(s, "new_best") else []
    if screen == TITLE:
        best = f"record {record}" if record else "no record yet"
        scr.dialog(6, "U N I T   H O P P E R", ["space play", "C     watch the computer", "Q     quit", "",
                                                best])
    elif screen == PAUSED:
        scr.dialog(8, "PAUSED", ["P     continue", "Q     menu"])
    elif screen == OVER:
        scr.dialog(6, "BONK!", [f"you ran {points}", *new_best, "", "space run again", "Q     menu"], "red")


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
