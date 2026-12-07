"""Unit Racer: a top-down race whose monitor, and every process behind it, is a Unit.

    pip install pygame-ce                      # or: pip install pygame
    python examples/unit_racer.py              # race three computer drivers over five lengths of road
    python examples/unit_racer.py --seed 7     # another circuit (each seed is a new track)
    python examples/unit_racer.py --players 2 --difficulty hard     # skip the menu

A menu first: 1 or 2 players, and how good the computer drivers are (easy, normal, hard,
expert). Alone, arrows or WASD drive; two players drive with arrows (player 1) and WASD
(player 2). Up is throttle, down brakes and reverses. Tab toggles player 1's autopilot,
P pauses, U shows the process Units, Enter races again, N makes a new track, M returns to the
menu, Esc quits.

**The race is a distance on the road**, not a number of laps. Every car must drive five circuit
lengths of road (`--lengths`), and only driving on the road counts: on tarmac, the kerbs or the
chequered line a car's road counter follows its progress along the centre line (backwards takes
it back), while on grass or sand it does not move at all. Cut a corner over the grass and you
lose the road you skipped; spin off and you gain nothing until you are back. So cars finish
after different numbers of laps, and the first to complete its road wins.

**The monitor** is a depth-8 Unit: 5**8 = 390 625 cells, exactly 625 x 625 pixels, one
character per pixel. Like a picture Unit, each path interleaves the row and column digits,
(y1, x1, y2, x2, y3, x3, y4, x4), so every two levels split an area of the screen 5 x 5.
Every frame the render process makes a new monitor Unit, and the window paints it through
the palette Unit, whose cells are Colours.

**Every process** is a function from Units to Units, run in order every frame; the side
panel shows them like a process monitor, each with the Unit it made and its time:

    track     seed                    -> track Unit (625 x 625 surfaces), line Unit (centre line)
    input     held keys               -> controls Unit: four bool cells
    driver    car, line, cars, track  -> controls Unit, for each computer car
    physics   car, controls, track    -> car Unit
    contact   car Units               -> car Units, pushed apart where two touch
    race      race, car Units         -> race Unit (countdown, clock, order), finished cars
    render    track, car Units, race  -> monitor Unit

A car is a Unit of typed cells: its position in fifth-pixels as five base-5 digits per axis
(so the first four digits of y and x, interleaved, are the path of its pixel on the
monitor), its heading as a unorm turn, its speed, its road, lap and progress counters, and bools.
"""
from __future__ import annotations

import argparse
import asyncio
import functools
import math
import time

import numpy as np
from unitgame import GLYPHS, RECORDS, Layout, font_file, load_records, save_records, unit_lines
from unitpixel import DIM_TEXT, RED, SCREEN, SHADOW, TEXT, YELLOW, Pixels

from unikoodi import Unit
from unikoodi.cells import Colour

LEVELS = 4                        # base-5 digits per axis
SIDE = 5 ** LEVELS                # the monitor is 625 x 625 pixels...
DEPTH = 2 * LEVELS                # ...a depth-8 Unit
FPS = 30
DT = 1 / FPS
LENGTHS = 5                       # the race: this many circuit lengths of road
CARS = 4
POINTS = 625                      # points on the centre line (four base-5 digits of progress)
HALF = 22                         # half the road's width, in pixels
VMAX = 210.0                      # top speed on tarmac, pixels per second

# ---------------------------------------------------------------------------
# Monitor addressing: pixel (x, y) is monitor cell Y_PART[y] + X_PART[x]
# ---------------------------------------------------------------------------


def _parts(levels: int):
    v = np.arange(5 ** levels, dtype=np.int64)
    y_part, x_part = np.zeros_like(v), np.zeros_like(v)
    for k in range(levels):                       # digit k, most significant first
        digit = (v // 5 ** (levels - 1 - k)) % 5
        y_part += digit * 5 ** (2 * levels - 1 - 2 * k)
        x_part += digit * 5 ** (2 * levels - 2 - 2 * k)
    return y_part, x_part


Y_PART, X_PART = _parts(LEVELS)
PIXEL_ORDER = Y_PART[:, None] + X_PART[None, :]   # row-major picture -> monitor Unit order


def pixel_path(x: int, y: int) -> tuple:
    """The monitor path of pixel (x, y)."""
    return Unit.path_at(int(Y_PART[y] + X_PART[x]), DEPTH)


# ---------------------------------------------------------------------------
# The palette Unit: one Colour cell per character the monitor may hold
# ---------------------------------------------------------------------------

COLOURS = {
    "g": (52, 118, 56), "h": (60, 130, 62),           # grass, in two shades
    "r": (70, 72, 80), "l": (214, 214, 200),          # tarmac, its centre line
    "k": (206, 52, 52), "w": (236, 236, 236),         # kerbs
    "s": (212, 188, 124),                             # sand
    "t": (30, 78, 40), "u": (22, 58, 30),             # trees, their shade
    "f": (244, 244, 244), "c": (18, 18, 22),          # the chequered line, the light plate
    "x": (28, 34, 50),                                # windscreens
    "1": (236, 72, 60), "2": (70, 140, 236),          # the cars
    "3": (244, 196, 56), "4": (172, 96, 226),
    "a": (255, 190, 60), "G": (80, 220, 110),         # countdown lights
}
PALETTE_CHARS = "".join(COLOURS)
PALETTE = Unit.from_values([Colour(*rgb) for rgb in COLOURS.values()])
DRIVERS = ("Red", "Blue", "Amber", "Violet")   # the cars' colours, car 1 to car 4

# How good the computer drivers are: their engines (a share of full power, the strongest car
# first) and their skill, how late they brake for corners (0-1).
DIFFICULTIES = {
    "easy": ((0.80, 0.77, 0.74), 0.0),
    "normal": ((0.92, 0.89, 0.86), 0.35),
    "hard": ((0.97, 0.95, 0.93), 0.7),
    "expert": ((1.0, 0.99, 0.98), 1.0),
}
LEVELS = list(DIFFICULTIES)
HUMAN_POWER = 0.94                               # an expert's engine is a little stronger than yours


def car_names(players: int) -> tuple:
    """What the panel calls each car: you (or P1 and P2), then the computer cars by colour."""
    humans = ("you",) if players == 1 else ("P1", "P2")
    return humans + DRIVERS[len(humans):]


def palette_lut(palette: Unit = PALETTE) -> np.ndarray:
    """A 256-entry RGB table from the palette Unit's Colour cells."""
    lut = np.zeros((256, 3), np.uint8)
    for char, colour in zip(PALETTE_CHARS, palette.cells):
        lut[ord(char)] = (colour.r, colour.g, colour.b)
    return lut


def monitor_codes(unit: Unit) -> np.ndarray:
    """A monitor (or track) Unit's cells as character codes, in Unit order."""
    return np.frombuffer(unit.text.encode("ascii"), np.uint8)


def monitor_picture(monitor: Unit, lut: np.ndarray) -> np.ndarray:
    """625 x 625 x 3 RGB, row-major, from a monitor Unit."""
    return lut[monitor_codes(monitor)[PIXEL_ORDER]]


COLUMN_ORDER = np.ascontiguousarray(PIXEL_ORDER.T)   # (x, y) -> monitor Unit order


def monitor_columns(monitor: Unit) -> np.ndarray:
    """The monitor's character codes indexed (x, y), as pygame's surfaces are: drawn as an 8-bit
    picture whose palette is the palette Unit, the codes go to the screen as they are."""
    return monitor_codes(monitor)[COLUMN_ORDER]


# ---------------------------------------------------------------------------
# State Units
# ---------------------------------------------------------------------------

CAR = Layout(
    x=("count", 5), y=("count", 5),               # fifth-pixels: 0 .. 3124
    heading="unorm",                              # a turn: 0 .. 1
    speed=("signed", 1.0),                        # a share of top speed, reversing below 0
    power="unorm",                                # engine: 1 for you, a little less for the others
    lap=("count", 2), progress=("count", 4),      # laps done; nearest centre-line point
    road=("count", 6),                            # centre-line points driven on the road
    armed="bool",                                 # past half distance this lap
    lap_start=("count", 7), best=("count", 5),    # in frames
    finished="bool", finish=("count", 7),
    skill="unorm",                                # a computer driver's cornering (0-1)
)
CONTROLS = Layout(up="bool", down="bool", left="bool", right="bool")
RACE = Layout(
    phase="int",                                  # 0 countdown, 1 racing, 2 you finished, 3 all done
    countdown=("count", 3), clock=("count", 7),   # frames
    goal=("count", 6),                            # the road to drive, in centre-line points
    first="int", second="int", third="int", fourth="int",   # car numbers 1-4 by place
    players="int", level="int",                   # human drivers (1-2); difficulty (LEVELS)
)
PLACES = ("first", "second", "third", "fourth")


def car_values(car: Unit) -> dict:
    v = CAR.read(car)
    v["x"], v["y"] = v["x"] / 5, v["y"] / 5
    v["angle"] = v["heading"] * 2 * math.pi
    return v


def set_car(car: Unit, **values) -> Unit:
    if "x" in values:
        values["x"] = round(values["x"] * 5)
    if "y" in values:
        values["y"] = round(values["y"] * 5)
    if "angle" in values:
        values["heading"] = (values.pop("angle") / (2 * math.pi)) % 1.0
    return CAR.set(car, **values)


# ---------------------------------------------------------------------------
# Small caches: arrays read once from an (immutable) Unit
# ---------------------------------------------------------------------------

_arrays: dict = {}


def _cached(unit: Unit, make):
    key = (id(unit), make)
    hit = _arrays.get(key)
    if hit is None or hit[0] is not unit:
        if len(_arrays) > 16:
            _arrays.clear()
        hit = _arrays[key] = (unit, make(unit))
    return hit[1]


def _line_points(line: Unit) -> np.ndarray:
    return np.array(line.cells, np.float64).reshape(-1, 2) / 5


def line_points(line: Unit) -> np.ndarray:
    """The centre line Unit as POINTS x 2 pixel coordinates."""
    return _cached(line, _line_points)


def track_codes(track: Unit) -> np.ndarray:
    return _cached(track, monitor_codes)


def surface(track: Unit, x: float, y: float) -> str:
    xi, yi = int(x), int(y)
    if not (0 <= xi < SIDE and 0 <= yi < SIDE):
        return "t"                                # beyond the edge: like a tree
    return chr(track_codes(track)[Y_PART[yi] + X_PART[xi]])


# ---------------------------------------------------------------------------
# Process: track
# ---------------------------------------------------------------------------

def _spline(points: np.ndarray, per: int = 48) -> np.ndarray:
    """A closed Catmull-Rom curve through the points."""
    n, t = len(points), np.linspace(0, 1, per, endpoint=False)[:, None]
    out = []
    for i in range(n):
        p0, p1, p2, p3 = (points[(i + k) % n] for k in (-1, 0, 1, 2))
        out.append(0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
                          + (3 * p1 - p0 - 3 * p2 + p3) * t ** 3))
    return np.concatenate(out)


def _resample(curve: np.ndarray, n: int) -> np.ndarray:
    closed = np.vstack([curve, curve[:1]])
    lengths = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(closed, axis=0).T))])
    at = np.linspace(0, lengths[-1], n, endpoint=False)
    return np.stack([np.interp(at, lengths, closed[:, 0]), np.interp(at, lengths, closed[:, 1])], 1)


def _circuit(rng) -> np.ndarray:
    """A centre line that keeps its distance from itself: POINTS x 2 pixels."""
    while True:
        k = int(rng.integers(9, 13))
        step = 2 * math.pi / k
        angles = np.arange(k) * step + rng.uniform(-0.3, 0.3, k) * step
        radii = rng.uniform(135, 252, k)
        corners = np.stack([312 + radii * np.cos(angles), 312 + radii * np.sin(angles)], 1)
        line = _resample(_spline(corners), POINTS)
        d = np.hypot(*(line[:, None, :] - line[None, :, :]).transpose(2, 0, 1))
        index = np.arange(POINTS)
        apart = np.abs(index[:, None] - index[None, :])
        apart = np.minimum(apart, POINTS - apart)
        if d[apart > 60].min() > 2 * HALF + 26 and line.min() > 46 and line.max() < SIDE - 46:
            return line


@functools.lru_cache(maxsize=8)     # Units are immutable: a seed's circuit is built once
def track_process(seed: int) -> tuple:
    """A new circuit: the track Unit (one surface character per pixel) and its centre line Unit
    (x, y in fifth-pixels for each of POINTS points)."""
    rng = np.random.default_rng(seed)
    line = _circuit(rng)
    ahead, behind = np.roll(line, -3, 0), np.roll(line, 3, 0)
    direction = ahead - behind
    direction /= np.hypot(*direction.T)[:, None]
    before, after = np.roll(direction, 4, 0), np.roll(direction, -4, 0)
    turn = before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0]        # signed curvature
    # Distance from every pixel to the centre line, and the nearest point, by stamping.
    reach = HALF + 18
    dist = np.full((SIDE, SIDE), np.inf, np.float32)
    near = np.zeros((SIDE, SIDE), np.int32)
    offs = np.arange(-reach, reach + 1)
    for i, (px, py) in enumerate(line):
        xs, ys = np.clip(int(px) + offs, 0, SIDE - 1), np.clip(int(py) + offs, 0, SIDE - 1)
        d = np.hypot(xs[None, :] + 0.5 - px, ys[:, None] + 0.5 - py).astype(np.float32)
        box = dist[np.ix_(ys, xs)]
        closer = d < box
        box[closer] = d[closer]
        dist[np.ix_(ys, xs)] = box
        nb = near[np.ix_(ys, xs)]
        nb[closer] = i
        near[np.ix_(ys, xs)] = nb
    yy, xx = np.mgrid[0:SIDE, 0:SIDE]
    pic = np.where(((xx // 25 + yy // 25) % 2) == 0, ord("g"), ord("h")).astype(np.uint8)
    # Sand on the outside of the sharper corners.
    side = np.sign(direction[near, 0] * (yy + 0.5 - line[near, 1]) - direction[near, 1] * (xx + 0.5 - line[near, 0]))
    sharp = np.abs(turn[near]) > 0.05
    outside = side == -np.sign(turn[near])        # the road turns towards the other side
    pic[(dist <= HALF + 18) & sharp & outside] = ord("s")
    kerb = (dist > HALF) & (dist <= HALF + 5)
    pic[kerb] = np.where((near[kerb] // 5) % 2 == 0, ord("k"), ord("w"))
    road = dist <= HALF
    pic[road] = ord("r")
    dashes = (dist <= 1.0) & ((near // 6) % 2 == 0)
    pic[dashes] = ord("l")
    start = road & (near <= 2)
    pic[start] = np.where(((xx[start] // 4 + yy[start] // 4) % 2) == 0, ord("f"), ord("c"))
    # Trees, well away from the road.
    for _ in range(70):
        tx, ty, r = int(rng.integers(8, SIDE - 8)), int(rng.integers(8, SIDE - 8)), int(rng.integers(5, 10))
        if dist[ty, tx] > HALF + 30 + r:
            disc = (xx - tx) ** 2 + (yy - ty) ** 2
            pic[disc <= r * r] = ord("t")
            pic[(disc <= r * r) & (xx - tx + yy - ty > r // 2)] = ord("u")
    cells = np.empty(SIDE * SIDE, np.uint8)
    cells[PIXEL_ORDER] = pic                      # row-major picture -> monitor Unit order
    track = Unit.from_chars(cells.tobytes().decode("ascii"))
    return track, Unit.from_values([round(v * 5) for v in line.ravel()])


def grid_cars(line: Unit, players: int = 1, difficulty: str = "normal") -> list:
    """Car Units on the grid behind the line: the strongest computer car in front, the human
    drivers at the back. Car 1 (and car 2 with two players) is driven by people."""
    engines, skill = DIFFICULTIES[difficulty]
    points = line_points(line)
    slots = []
    for n in range(CARS):                           # grid slot 0 is the front
        i = (POINTS - 7 - 6 * n) % POINTS
        ahead = points[(i + 2) % POINTS] - points[i - 2]
        normal = np.array([-ahead[1], ahead[0]]) / np.hypot(*ahead)
        x, y = points[i] + normal * (8 if n % 2 else -8)
        slots.append((x, y, math.atan2(ahead[1], ahead[0]), i))
    cars = []
    for car in range(CARS):                         # car 1 at the back
        x, y, angle, i = slots[CARS - 1 - car]
        human = car < players
        power = HUMAN_POWER if human else engines[CARS - 1 - car]
        cars.append(set_car(CAR.new(), x=x, y=y, angle=angle, progress=i, power=power,
                            skill=0.0 if human else skill))
    return cars


# ---------------------------------------------------------------------------
# Processes: input and drivers
# ---------------------------------------------------------------------------

def input_process(held: set) -> Unit:
    """One driver's held keys ("up", "down", "left", "right") as a controls Unit."""
    return CONTROLS.new(**{k: k in held for k in ("up", "down", "left", "right")})


def driver_process(car: Unit, line: Unit, cars: list = (), track: Unit | None = None) -> Unit:
    """A computer driver: aims at the centre line ahead, pulls out beside a slower car just in
    front, lifts for corners, and reverses out when a tree is in its way."""
    c = car_values(car)
    points = line_points(line)
    v = c["speed"] * VMAX
    look = 6 + int(abs(v) / 14)
    i = (c["progress"] + look) % POINTS
    target = points[i]
    if track is not None:
        nose = surface(track, c["x"] + 10 * math.cos(c["angle"]), c["y"] + 10 * math.sin(c["angle"]))
        if nose in "tu":                           # back out, turning the nose towards the road
            want = math.atan2(target[1] - c["y"], target[0] - c["x"])
            diff = (want - c["angle"] + math.pi) % (2 * math.pi) - math.pi
            return CONTROLS.new(down=True, left=diff > 0, right=diff <= 0)
    ahead = points[(i + 2) % POINTS] - points[i - 2]
    normal = np.array([-ahead[1], ahead[0]]) / max(1e-6, float(np.hypot(*ahead)))
    for other in cars:
        o = car_values(other)
        gap = (o["progress"] - c["progress"]) % POINTS
        if other is not car and 0 < gap < 14 and o["speed"] <= c["speed"] + 0.05:
            beside = float(np.dot(np.array([o["x"], o["y"]]) - points[o["progress"]], normal))
            target = target - normal * (13 if beside >= 0 else -13)   # the other side of it
            break
    want = math.atan2(target[1] - c["y"], target[0] - c["x"])
    diff = (want - c["angle"] + math.pi) % (2 * math.pi) - math.pi
    # How much the road turns further on: slow down to suit.
    a, b, d = (points[(c["progress"] + look + k) % POINTS] for k in (0, 18, 36))
    bend = abs((math.atan2(d[1] - b[1], d[0] - b[0]) - math.atan2(b[1] - a[1], b[0] - a[0]) + math.pi)
               % (2 * math.pi) - math.pi)
    skill = c["skill"]                              # better drivers brake later and less
    corner = VMAX * c["power"] * max(0.42 + 0.1 * skill, 1 - (1.15 - 0.4 * skill) * bend)
    return CONTROLS.new(up=v < corner, down=v > corner + 25,
                        left=diff < -0.06, right=diff > 0.06)


# ---------------------------------------------------------------------------
# Process: physics
# ---------------------------------------------------------------------------

GRIP = {"r": 1.0, "l": 1.0, "f": 1.0, "c": 1.0, "k": 0.92, "w": 0.92, "g": 0.42, "h": 0.42, "s": 0.26}


ROAD = set("rlfckw")                              # tarmac, its line, the chequers, kerbs


def _progress(points: np.ndarray, x: float, y: float, last: int) -> int:
    window = (last + np.arange(-10, 31)) % POINTS
    d = np.hypot(points[window, 0] - x, points[window, 1] - y)
    return int(window[d.argmin()])


def physics_process(car: Unit, controls: Unit, track: Unit, line: Unit, race: Unit) -> Unit:
    """One frame of driving: throttle, brakes, steering, surface grip, trees, the road driven
    (only on the road: grass and sand do not count) and laps."""
    c, k, r = car_values(car), CONTROLS.read(controls), RACE.read(race)
    if r["phase"] == 0:                            # on the grid until the lights go out
        return car
    if c["finished"]:
        k = {"up": False, "down": abs(c["speed"]) > 0.05, "left": False, "right": False}
    v = c["speed"] * VMAX
    top = VMAX * c["power"] * GRIP.get(surface(track, c["x"], c["y"]), 0.4)
    if k["up"]:
        v += (150 if v >= 0 else 330) * DT
    elif k["down"]:
        v -= (330 if v > 0 else 90) * DT
    else:
        v -= math.copysign(min(abs(v), 60 * DT), v)
    if v > top:                                   # off the tarmac: the car is dragged down
        v = max(top, v - 420 * DT)
    v = max(-0.25 * VMAX, min(VMAX, v))
    turn = 2.7 * min(1.0, max(0.35, abs(v) / 70)) * DT * (1 if v >= 0 else -1)
    angle = c["angle"] + turn * (k["right"] - k["left"])
    x, y = c["x"] + v * math.cos(angle) * DT, c["y"] + v * math.sin(angle) * DT
    if surface(track, x, y) in "tu":               # a tree or the edge: bounce back, clear of it
        back = 2.0 if v >= 0 else -2.0
        x, y = c["x"] - back * math.cos(angle), c["y"] - back * math.sin(angle)
        if surface(track, x, y) in "tu":
            x, y = c["x"], c["y"]
        v = -0.3 * v
    points = line_points(line)
    progress = _progress(points, x, y, c["progress"])
    road = c["road"]
    if surface(track, x, y) in ROAD:              # along the centre line, on the road only
        road = max(0, road + (progress - c["progress"] + POINTS // 2) % POINTS - POINTS // 2)
    lap, armed, lap_start, best = c["lap"], c["armed"], c["lap_start"], c["best"]
    if abs(progress - POINTS // 2) < 30 and progress > c["progress"]:
        armed = True
    if armed and c["progress"] > POINTS - 60 and progress < 60:   # over the line, going forward
        lap, armed = lap + 1, False
        lap_time = r["clock"] - lap_start
        best = min(best, lap_time) if best else lap_time
        lap_start = r["clock"]
    return set_car(car, x=x, y=y, angle=angle, speed=v / VMAX, progress=progress, road=road,
                   lap=lap, armed=armed, lap_start=lap_start, best=min(best, 5 ** 5 - 1))


# ---------------------------------------------------------------------------
# Process: contact
# ---------------------------------------------------------------------------

def contact_process(cars: list) -> list:
    """Cars closer than a car's length are pushed apart, and both lose a little speed."""
    vals = [car_values(c) for c in cars]
    moved = [dict(x=v["x"], y=v["y"], speed=v["speed"]) for v in vals]
    for i in range(len(cars)):
        for j in range(i + 1, len(cars)):
            dx, dy = moved[j]["x"] - moved[i]["x"], moved[j]["y"] - moved[i]["y"]
            d = math.hypot(dx, dy)
            if d < 13:
                push = (13 - d) / 2
                ux, uy = (dx / d, dy / d) if d > 1e-6 else (1.0, 0.0)
                moved[i]["x"] -= ux * push
                moved[i]["y"] -= uy * push
                moved[j]["x"] += ux * push
                moved[j]["y"] += uy * push
                moved[i]["speed"] *= 0.94
                moved[j]["speed"] *= 0.94
    return [set_car(car, **m) if m != dict(x=v["x"], y=v["y"], speed=v["speed"]) else car
            for car, m, v in zip(cars, moved, vals)]


# ---------------------------------------------------------------------------
# Process: race control
# ---------------------------------------------------------------------------

def distance(car: Unit) -> float:
    """How far a car has come: the road it has driven, in centre-line points (finished cars
    first, by their time)."""
    c = CAR.read(car)
    if c["finished"]:
        return 1e9 - c["finish"]
    return c["road"]


def race_process(race: Unit, cars: list) -> tuple:
    r = RACE.read(race)
    phase, countdown, clock = r["phase"], r["countdown"], r["clock"]
    if phase == 0:
        countdown -= 1
        if countdown <= 0:
            phase = 1
    else:
        clock += 1
    out = []
    for car in cars:
        c = CAR.read(car)
        if not c["finished"] and c["road"] >= r["goal"]:
            car = CAR.set(car, finished=True, finish=clock)
        out.append(car)
    done = [CAR.get(c, "finished") for c in out]
    humans = max(1, r["players"])
    if phase == 1 and all(done[:humans]):           # every person has finished
        phase = 2
    last_human = max(CAR.get(c, "finish") for c in out[:humans])
    if phase >= 1 and (all(done) or (phase == 2 and clock - last_human > 20 * FPS)):
        phase = 3
    order = sorted(range(len(out)), key=lambda n: -distance(out[n]))
    race = RACE.set(race, phase=phase, countdown=max(0, countdown), clock=clock,
                    **{place: n + 1 for place, n in zip(PLACES, order)})
    return race, out


def new_race(lengths: int = LENGTHS, players: int = 1, difficulty: str = "normal") -> Unit:
    return RACE.new(phase=0, countdown=3 * FPS + 20, goal=lengths * POINTS, first=1, second=2, third=3, fourth=4,
                    players=players, level=LEVELS.index(difficulty))


# ---------------------------------------------------------------------------
# Process: render
# ---------------------------------------------------------------------------

def _draw_car(buf: np.ndarray, x: float, y: float, angle: float, body: str):
    xs = np.arange(max(0, int(x) - 9), min(SIDE, int(x) + 10))
    ys = np.arange(max(0, int(y) - 9), min(SIDE, int(y) + 10))
    if not len(xs) or not len(ys):
        return
    dx, dy = xs[None, :] + 0.5 - x, ys[:, None] + 0.5 - y
    ca, sa = math.cos(angle), math.sin(angle)
    along, across = dx * ca + dy * sa, -dx * sa + dy * ca
    cells = Y_PART[ys][:, None] + X_PART[xs][None, :]
    car = (np.abs(along) <= 7) & (np.abs(across) <= 4)
    buf[cells[car]] = ord(body)
    screen = car & (along >= 0.5) & (along <= 3.5) & (np.abs(across) <= 3)
    buf[cells[screen]] = ord("x")


def _draw_glyph(buf: np.ndarray, glyph: Unit, cx: int, cy: int, scale: int, char: str):
    for r, row in enumerate(glyph.to_nested()):
        for col, on in enumerate(row):
            if on:
                ys = np.arange(cy + (r - 2.5) * scale, cy + (r - 1.5) * scale, dtype=int)
                xs = np.arange(cx + (col - 2.5) * scale, cx + (col - 1.5) * scale, dtype=int)
                buf[Y_PART[ys][:, None] + X_PART[xs][None, :]] = ord(char)


def render_process(track: Unit, cars: list, race: Unit) -> Unit:
    """The monitor Unit: the track, the cars, and the start lights while they count down."""
    buf = track_codes(track).copy()
    for n, car in reversed(list(enumerate(cars))):  # you are drawn on top
        c = car_values(car)
        _draw_car(buf, c["x"], c["y"], c["angle"], str(n + 1))
    r = RACE.read(race)
    if r["phase"] == 0 or (r["phase"] == 1 and r["clock"] < FPS):
        plate = slice(SIDE // 2 - 45, SIDE // 2 + 45)
        buf[Y_PART[plate][:, None] + X_PART[plate][None, :]] = ord("c")
        if r["phase"] == 0:
            digit = str(min(3, 1 + r["countdown"] // FPS))
            _draw_glyph(buf, GLYPHS[digit], SIDE // 2 + 6, SIDE // 2, 14, "a")
        else:
            _draw_glyph(buf, GLYPHS["0"], SIDE // 2 + 6, SIDE // 2, 14, "G")
    return Unit.from_chars(buf.tobytes().decode("ascii"))


# ---------------------------------------------------------------------------
# The scheduler: every process, in order, with its Units and timing
# ---------------------------------------------------------------------------

class Racer:
    """The game: Units for the track, the cars, their controls, the race and the monitor."""

    def __init__(self, seed: int = 1, lengths: int = LENGTHS, players: int = 1, difficulty: str = "normal"):
        if players not in (1, 2) or difficulty not in DIFFICULTIES:
            raise ValueError("players is 1 or 2; difficulty one of " + ", ".join(LEVELS))
        self.seed, self.lengths, self.players, self.difficulty = seed, lengths, players, difficulty
        self.stats: dict = {}
        self.track, self.line = self._run("track", track_process, seed)
        self.restart()

    def restart(self):
        self.cars = grid_cars(self.line, self.players, self.difficulty)
        self.controls = [CONTROLS.new() for _ in self.cars]
        self.race = new_race(self.lengths, self.players, self.difficulty)
        self.monitor = render_process(self.track, self.cars, self.race)
        self.recorded = False

    def _run(self, name: str, fn, *args):
        """Run one process, keeping its time (a running average per frame) and the size of
        the Unit it made (the first, when it makes several)."""
        start = time.perf_counter()
        out = fn(*args)
        ms = (time.perf_counter() - start) * 1000
        first = out[0] if isinstance(out, (tuple, list)) else out
        st = self.stats.setdefault(name, {"ms": ms, "frame_ms": 0.0, "calls": 0})
        st.update(depth=first.depth(), cells=len(first), count=len(out) if isinstance(out, list) else 1)
        st["frame_ms"] += ms
        st["calls"] += 1
        return out

    def _frame_done(self):
        """Fold this frame's time per process into its running average."""
        for st in self.stats.values():
            if st["calls"]:
                st["ms"] = st["ms"] * 0.9 + st["frame_ms"] * 0.1
                st["per_frame"], st["frame_ms"], st["calls"] = st["calls"], 0.0, 0

    def step(self, held: set, autopilot: bool = False, held2: set = frozenset()):
        """One frame: every process once. `held` are player 1's keys, `held2` player 2's."""
        people = [self._run("input", input_process, keys) for keys in (held, held2)[:self.players]]
        if autopilot:
            people[0] = driver_process(self.cars[0], self.line, self.cars, self.track)
        drivers = [self._run("driver", driver_process, car, self.line, self.cars, self.track)
                   for car in self.cars[self.players:]]
        self.controls = people + drivers
        self.cars = [self._run("physics", physics_process, car, k, self.track, self.line, self.race)
                     for car, k in zip(self.cars, self.controls)]
        self.cars = self._run("contact", contact_process, self.cars)
        self.race, self.cars = self._run("race", race_process, self.race, self.cars)
        self.monitor = self._run("render", render_process, self.track, self.cars, self.race)
        self._frame_done()

    # --- for the panel ------------------------------------------------------
    def place(self, n: int = 1) -> int:
        r = RACE.read(self.race)
        return next(i + 1 for i, p in enumerate(PLACES) if r[p] == n)

    @property
    def names(self) -> tuple:
        return car_names(self.players)

    def record(self, records: Unit) -> Unit:
        """Once you finish a race of your own: your best time and wins in the arcade records Unit
        (two-player races are not records)."""
        if self.recorded or self.players != 1 or not CAR.get(self.cars[0], "finished"):
            return records
        self.recorded = True
        finish = CAR.get(self.cars[0], "finish")
        best = RECORDS.get(records, "racer_best")
        records = RECORDS.set(records, racer_best=min(best, finish) if best else finish)
        if self.place() == 1:
            records = RECORDS.set(records, racer_wins=RECORDS.get(records, "racer_wins") + 1)
        save_records(records)
        return records


def road_share(c: dict, r: dict) -> float:
    """How much of the race's road a car has driven, 0-1."""
    return 1.0 if c["finished"] else min(1.0, c["road"] / max(1, r["goal"]))


def clock_text(frames: int) -> str:
    s = frames / FPS
    return f"{int(s // 60)}:{s % 60:04.1f}"


# ---------------------------------------------------------------------------
# The window
# ---------------------------------------------------------------------------

MARGIN, PANEL = 20, 300                   # PANEL: the side panel's width in a window of our own
BACKGROUND, INK, DIM = (10, 13, 22), (214, 220, 234), (120, 130, 152)
ARROWS = {"up": "K_UP", "down": "K_DOWN", "left": "K_LEFT", "right": "K_RIGHT"}
WASD = {"up": "K_w", "down": "K_s", "left": "K_a", "right": "K_d"}
ORDINAL = {1: "1st", 2: "2nd", 3: "3rd", 4: "4th"}


class Window:
    """Draws the game: the monitor Unit at 1:1, and a side panel. `surface` is an existing
    window (the arcade's) to draw into; without one, the racer opens a window of its own."""

    def __init__(self, pygame, game: Racer, surface=None):
        self.pg, self.game = pygame, game
        if surface is None:
            surface = pygame.display.set_mode((SIDE + 3 * MARGIN + PANEL, SIDE + 2 * MARGIN))
            pygame.display.set_caption("Unit Racer")
        self.surface = surface
        width, height = surface.get_size()          # a large window shows the monitor 2x, 3x...
        self.zoom = max(1, min((height - 2 * MARGIN) // SIDE, (width - 3 * MARGIN - PANEL) // SIDE))
        self.view = SIDE * self.zoom
        self.panel = width - self.view - 3 * MARGIN
        path = font_file("dejavusansmono", "monospace")
        self.font, self.small = pygame.font.Font(path, 17), pygame.font.Font(path, 13)
        self.big = pygame.font.Font(path, 30)
        self.big.set_bold(True)
        self.lut = palette_lut()
        self.palette = [tuple(int(v) for v in rgb) for rgb in self.lut]
        self.rendered = {}
        self.units = False
        self.records = load_records()

    def text(self, x, y, s, font=None, colour=INK):
        key = (s, id(font or self.font), colour)            # most of the panel repeats frame to frame
        if key not in self.rendered:
            if len(self.rendered) > 2000:
                self.rendered.clear()
            self.rendered[key] = (font or self.font).render(s, True, colour)
        self.surface.blit(self.rendered[key], (x, y))

    def draw(self, autopilot: bool, paused: bool):
        pg, g, s = self.pg, self.game, self.surface
        s.fill(BACKGROUND)
        picture = pg.surfarray.make_surface(monitor_columns(g.monitor))
        picture.set_palette(self.palette)
        if self.zoom > 1:                           # every monitor cell as zoom x zoom pixels
            picture = pg.transform.scale(picture, (self.view, self.view))
        s.blit(picture, (MARGIN, MARGIN))
        pg.draw.rect(s, (60, 72, 104), (MARGIN - 3, MARGIN - 3, self.view + 6, self.view + 6), 2, border_radius=6)
        x0, y = self.view + 2 * MARGIN, MARGIN
        r = RACE.read(g.race)
        self.text(x0, y, "UNIT RACER", self.big, COLOURS["3"])
        y += 40
        self.text(x0, y, f"time {clock_text(r['clock'])} · {LEVELS[r['level']]} drivers", self.small, DIM)
        y += 22
        for n in range(g.players):                  # each person: road, place, laps, speed
            you = car_values(g.cars[n])
            name = g.names[n]
            self.text(x0, y, f"{name}  road {road_share(you, r):4.0%}  {ORDINAL[g.place(n + 1)]}  "
                             f"laps {you['lap']}",
                      self.font if g.players == 1 else self.small, INK)
            y += 22 if g.players == 1 else 18
            width = min(self.panel - 10, 420)       # the road driven, and the speed under it
            pg.draw.rect(s, (40, 48, 70), (x0, y, width, 8), border_radius=4)
            pg.draw.rect(s, COLOURS[str(n + 1)], (x0, y, int(width * road_share(you, r)), 8), border_radius=4)
            on_road = surface(g.track, you["x"], you["y"]) in ROAD
            where = "" if on_road or you["finished"] else "  off road: not counting"
            auto = "  autopilot" if autopilot and n == 0 else ""
            best = f"  best lap {clock_text(you['best'])}" if you["best"] else ""
            self.text(x0, y + 11, f"{abs(you['speed']) * VMAX:4.0f} px/s{auto}{where or best}", self.small,
                      COLOURS["k"] if where else DIM)
            y += 32
        y += 4
        for place in PLACES:
            n = r[place]
            c = car_values(g.cars[n - 1])
            pg.draw.rect(s, COLOURS[str(n)], (x0, y + 4, 12, 12), border_radius=3)
            done = clock_text(c["finish"]) if c["finished"] else f"{road_share(c, r):.0%} L{c['lap']}"
            self.text(x0 + 20, y, f"{ORDINAL[PLACES.index(place) + 1]} {g.names[n - 1]:<7}{done:>9}",
                      self.small)
            y += 19
        y += 12
        if self.units:
            self._units(x0, y)
        else:
            self._processes(x0, y)
        help_y = self.view + MARGIN - 52
        drive = "P1 arrows · P2 WASD" if g.players == 2 else "arrows/WASD drive · Tab autopilot"
        self.text(x0, help_y, drive, self.small, DIM)
        self.text(x0, help_y + 17, "P pause · U Units · N track · M menu", self.small, DIM)
        self.text(x0, help_y + 34, "Enter race again · Esc leaves", self.small, DIM)
        if paused:
            self._banner(["PAUSED", "P to go on"])
        elif r["phase"] >= 2:
            self._results(r)

    def _processes(self, x0, y):
        self.text(x0, y, "process  runs  Unit         ms", self.small, DIM)
        y += 18
        for name in ("track", "input", "driver", "physics", "contact", "race", "render"):
            st = self.game.stats.get(name)
            if not st:
                continue
            runs = "once" if name == "track" else f"{st.get('per_frame', 1)}/f"
            self.text(x0, y, f"{name:<8} {runs:>4}  d{st['depth']} {st['cells']:>7,} {st['ms']:6.1f}", self.small)
            y += 17
        self.text(x0, y + 6, "monitor: depth 8, 625 x 625 cells", self.small, DIM)
        self.text(x0, y + 23, f"palette: {len(PALETTE)} Colour cells", self.small, DIM)

    def _units(self, x0, y):
        car, k = self.game.cars[0], self.game.controls[0]
        lines = (unit_lines(car, CAR.size, "your car Unit") + unit_lines(k, CONTROLS.size, "controls Unit")
                 + unit_lines(self.game.race, RACE.size, "race Unit"))
        for line in lines[:18]:
            self.text(x0, y, line, self.small, INK if not line.startswith(" ") else DIM)
            y += 16

    def _banner(self, lines):
        box = self.pg.Rect(0, 0, 360, 40 + 30 * len(lines))
        box.center = (MARGIN + self.view // 2, MARGIN + self.view // 2)
        layer = self.pg.Surface(box.size, self.pg.SRCALPHA)
        layer.fill((8, 11, 20, 225))
        self.surface.blit(layer, box.topleft)
        self.pg.draw.rect(self.surface, COLOURS["3"], box, 2, border_radius=10)
        for i, line in enumerate(lines):
            font = self.big if i == 0 else self.font
            surf = font.render(line, True, COLOURS["3"] if i == 0 else INK)
            self.surface.blit(surf, (box.centerx - surf.get_width() // 2, box.top + 20 + 32 * i))

    def _results(self, r):
        g = self.game
        if g.players == 1:
            head = f"you finished {ORDINAL[g.place()]}" if CAR.get(g.cars[0], "finished") else "race over"
        else:
            winner = min((1, 2), key=g.place)
            head = f"{g.names[winner - 1]} beats {g.names[2 - winner]}"
        lines = [head]
        for i, place in enumerate(PLACES):
            c = car_values(g.cars[r[place] - 1])
            done = f"{clock_text(c['finish'])}  {c['lap']} laps" if c["finished"] else f"{road_share(c, r):.0%}"
            lines.append(f"{i + 1}. {g.names[r[place] - 1]:<7} {done}")
        if g.players == 1:
            best = RECORDS.get(self.records, "racer_best")
            lines.append(f"record {clock_text(best) if best else '-'} · wins {RECORDS.get(self.records, 'racer_wins')}")
        lines.append("Enter again · N new track · M menu")
        self._banner(lines)

    def menu(self, players: int, difficulty: str):
        """The start menu over the monitor: players and the computer drivers' difficulty."""
        engines, skill = DIFFICULTIES[difficulty]
        self.draw(False, False)
        self._banner([
            "UNIT RACER",
            f"players: {players}   (1 / 2)",
            f"drivers: ◀ {difficulty} ▶   (← / →)",
            f"engines {engines[0]:.0%} · cornering {skill:.0%}",
            "P1 arrows · P2 WASD" if players == 2 else "arrows or WASD drive",
            "Enter: race",
        ])


def snapshot(game: Racer) -> dict:
    """What the sounds are made from: the race phase, the countdown light, the people's laps and
    places, and whether one of them is touching another car."""
    r = RACE.read(game.race)
    people = range(game.players)
    cars = [car_values(c) for c in game.cars]
    touching = any(math.hypot(cars[i]["x"] - c["x"], cars[i]["y"] - c["y"]) < 14
                   for i in people for j, c in enumerate(cars) if j != i)
    return {"phase": r["phase"], "light": min(3, 1 + r["countdown"] // FPS),
            "laps": [cars[i]["lap"] for i in people], "places": [game.place(i + 1) for i in people],
            "touching": touching}


def sounds(a: dict, b: dict) -> list:
    """The sounds one frame calls for (see unitsound.py)."""
    if b["phase"] == 0:
        return ["beep"] if b["light"] < a["light"] else []
    if a["phase"] == 0:
        return ["go"]
    out = []
    if b["phase"] >= 2 and a["phase"] < 2:
        out.append("win" if 1 in b["places"] else "end")
    elif any(lb > la for la, lb in zip(a["laps"], b["laps"])):
        out.append("lap")
    if b["phase"] == 1 and any(pb < pa for pa, pb in zip(a["places"], b["places"])):
        out.append("pass")
    if b["touching"] and not a["touching"]:
        out.append("bump")
    return out


def _touch_layouts():
    from unittouch import BACK, PAUSE, Button, dpad, top
    race = [Button("left", "steer_left", "<"), Button("right", "steer_right", ">"),
            Button("up", "a", "GAS"), Button("down", "b", "BRAKE")] + top(BACK, PAUSE, ("NEW", "K_n", "n"),
                                                                       ("U", "K_u", "u"), ("PIX", "K_F2", ""))
    menu = dpad(Button("go", "a", "GO", held=False, key="K_RETURN", char="\r"),
                Button("players", "b", "1P/2P", held=False), horizontal_only=True, keys=True) + top(BACK)
    return race, menu


# ---------------------------------------------------------------------------
# The unipixel screen: a camera over the track, drawn straight onto the grid
# ---------------------------------------------------------------------------

PAD = 320                                         # grass around the monitor, so the camera can look past it
_TEXTURE: dict = {}


def track_picture(track: Unit) -> np.ndarray:
    """The track as a textured RGB picture (with PAD pixels of grass round it): stripes mown in
    the grass, grain in the tarmac and sand, light and shade in the trees. Made once a track."""
    key = id(track)
    if key not in _TEXTURE:
        _TEXTURE.clear()
        lut = palette_lut().astype(np.float32)
        codes = np.frombuffer(track.text.encode("ascii"), np.uint8)[PIXEL_ORDER]
        rgb = lut[codes]                                       # the table is indexed by character code
        ys, xs = np.mgrid[0:SIDE, 0:SIDE]
        grain = np.random.default_rng(3).random((SIDE, SIDE)).astype(np.float32) - 0.5
        grass = np.isin(codes, np.frombuffer(b"gh", np.uint8))
        stripes = np.where(((xs + ys) // 14) % 2 == 0, 1.07, 0.94).astype(np.float32)
        shade = np.where(grass, stripes + 0.08 * grain, 1 + 0.1 * grain)
        trees = np.isin(codes, np.frombuffer(b"tu", np.uint8))
        shade = np.where(trees, 1 + 0.35 * grain, shade)
        rgb = np.clip(rgb * shade[..., None], 0, 255)
        out = np.empty((SIDE + 2 * PAD, SIDE + 2 * PAD, 3), np.float32)
        out[:] = lut[ord("g")] * 0.85
        out[PAD:PAD + SIDE, PAD:PAD + SIDE] = rgb
        _TEXTURE[key] = out
    return _TEXTURE[key]


CAR_RGB = {str(n): COLOURS[str(n)] for n in range(1, 5)}


def _car(pen, x: float, y: float, angle: float, rgb, shadow: bool = False):
    """A car seen from above: its body, cabin and windscreen, headlights at the front."""
    ca, sa = math.cos(angle), math.sin(angle)

    def box(a0, a1, c0, c1):
        return [(x + a * ca - c * sa, y + a * sa + c * ca) for a, c in ((a0, c0), (a1, c0), (a1, c1), (a0, c1))]

    if shadow:
        pen.poly([(px + 2, py + 3) for px, py in box(-7, 7, -4, 4)], (0, 0, 0), 0.35)
        return
    pen.poly(box(-7, 7, -4, 4), rgb)
    pen.poly(box(-5.5, 3.5, -3, 3), tuple(c * 0.75 for c in rgb))               # the cabin
    pen.poly(box(0.5, 3.5, -3, 3), (40, 50, 74))                                 # the windscreen
    pen.poly(box(-5.5, -4, -2.6, 2.6), (40, 50, 74))                             # the rear window
    for side in (-3, 2):
        pen.poly(box(6, 7, side, side + 1), (255, 250, 210))                     # headlights


def pixels(fr, game: Racer, autopilot: bool = False, paused: bool = False, menu=None, records=None,
           units: bool = False):
    """The race on the unipixel grid: a camera following your car (both cars, for two players)
    two monitor pixels to a unipixel, then the race's standings and a map over it."""
    picture = track_picture(game.track)
    cars = [car_values(c) for c in game.cars]
    r = RACE.read(game.race)
    people = cars[:game.players]
    cx = sum(c["x"] for c in people) / len(people)
    cy = sum(c["y"] for c in people) / len(people)
    k = 2.0
    if game.players == 2:                                       # zoom out to keep both in view
        spread = max(abs(people[0]["x"] - people[1]["x"]) / (fr.cols - 30),
                     abs(people[0]["y"] - people[1]["y"]) / (fr.rows - 30))
        k = min(4.0, max(2.0, spread))
    w, h = fr.cols * k, fr.rows * k
    left = min(max(cx - w / 2, -PAD + 1), SIDE + PAD - w - 1)
    top = min(max(cy - h / 2, -PAD + 1), SIDE + PAD - h - 1)
    xs = (left + PAD + (np.arange(fr.cols) + 0.5) * k).astype(int).clip(0, SIDE + 2 * PAD - 2)
    ys = (top + PAD + (np.arange(fr.rows) + 0.5) * k).astype(int).clip(0, SIDE + 2 * PAD - 2)
    view = (picture[ys][:, xs] + picture[ys + 1][:, xs] + picture[ys][:, xs + 1] + picture[ys + 1][:, xs + 1]) / 4
    fr.rgb[:] = view
    fr.alpha[:] = 1.0
    pen = fr.plane(-left / k, -top / k, 1 / k)
    for n in reversed(range(len(cars))):
        c = cars[n]
        _car(pen, c["x"], c["y"], c["angle"], None, shadow=True)
    for n in reversed(range(len(cars))):                        # you are drawn on top
        c = cars[n]
        layer = fr.layer()
        _car(pen.on(layer), c["x"], c["y"], c["angle"], CAR_RGB[str(n + 1)])
        fr.stamp(layer)
    _lights(fr, r)
    _hud(fr, game, cars, r, autopilot, units)
    _minimap(fr, game, cars)
    if menu:
        players, difficulty = menu
        engines, skill = DIFFICULTIES[difficulty]
        fr.dialog(0, fr.cols, fr.rows // 5, "UNIT RACER", [
            f"PLAYERS: {players}   (1 / 2)", f"DRIVERS: < {difficulty} >",
            f"ENGINES {engines[0]:.0%} · CORNERING {skill:.0%}",
            "P1 ARROWS · P2 WASD" if players == 2 else "ARROWS OR WASD DRIVE", "", "ENTER: RACE"])
    elif paused:
        fr.dialog(0, fr.cols, fr.rows // 3, "PAUSED", ["P TO GO ON"])
    elif r["phase"] >= 2:
        fr.dialog(0, fr.cols, fr.rows // 6, *_results(game, cars, r, records))


def _lights(fr, r):
    """The start lights: red, red, red... then green."""
    if not (r["phase"] == 0 or (r["phase"] == 1 and r["clock"] < FPS)):
        return
    lit = 0 if r["phase"] == 1 else 3 - min(3, 1 + r["countdown"] // FPS)
    size, gap = 7, 18
    x0 = fr.cols / 2 - gap * 1.5
    fr.rect(x0 - 6, 34, x0 + gap * 3 - 6 + 6, 34 + 2 * size + 6, (16, 16, 22))
    for i in range(3):
        on = r["phase"] == 1 or i <= lit
        colour = (80, 230, 110) if r["phase"] == 1 else (240, 60, 50) if on else (60, 24, 24)
        if on:
            fr.disc(x0 + i * gap + gap / 2 - 3, 34 + size + 3, size + 3, colour, 0.3)
        fr.disc(x0 + i * gap + gap / 2 - 3, 34 + size + 3, size, colour)


def _hud(fr, game, cars, r, autopilot, units):
    """Time and drivers at the top left, your place and laps at the top right, the standings,
    and your speed (and whether the road counts) at the bottom."""
    box = (8, 10, 20)
    lines = [("UNIT RACER", YELLOW), (f"TIME {clock_text(r['clock'])}", TEXT),
             (f"{LEVELS[r['level']]} DRIVERS", DIM_TEXT)]
    fr.rect(2, 2, 4 + max(fr.text_width(t) for t, _ in lines) + 6, 5 + 7 * len(lines), box, 0.6)
    fr.lines(5, 5, lines)
    y = 5 + 7 * len(lines) + 4
    rows = []
    for i, place in enumerate(PLACES):
        n = r[place]
        c = cars[n - 1]
        done = clock_text(c["finish"]) if c["finished"] else f"{road_share(c, r):.0%} L{c['lap']}"
        rows.append((n, f"{i + 1} {game.names[n - 1][:7]:<7} {done}"))
    width = max(fr.text_width(t) for _, t in rows) + 14
    fr.rect(2, y - 3, width, y + 7 * len(rows), box, 0.6)
    for i, (n, text) in enumerate(rows):
        fr.rect(5, y + 7 * i, 9, y + 7 * i + 5, CAR_RGB[str(n)])
        fr.text(12, y + 7 * i, text, TEXT)
    for n in range(game.players):                               # your place, laps, road and speed
        you = cars[n]
        place = ORDINAL[game.place(n + 1)].upper()
        size = 3 if game.players == 1 else 2
        right = fr.cols - 4 - (n * (fr.cols // 3))
        tw = fr.text_width(place, size)
        fr.rect(right - max(tw, 52) - 5, 2, right + 2, 13 + 5 * size + 10, box, 0.6)
        fr.text(right - tw, 5, place, CAR_RGB[str(n + 1)], size, shadow=SHADOW)
        fr.text(right - 52, 9 + 5 * size, f"LAP {you['lap']}", TEXT)
        bar = 52 * road_share(you, r)
        fr.rect(right - 52, 16 + 5 * size, right, 19 + 5 * size, (40, 48, 70))
        fr.rect(right - 52, 16 + 5 * size, right - 52 + bar, 19 + 5 * size, CAR_RGB[str(n + 1)])
        on_road = surface(game.track, you["x"], you["y"]) in ROAD
        speed = f"{abs(you['speed']) * VMAX:3.0f} PX/S" + ("  AUTOPILOT" if autopilot and n == 0 else "")
        y = fr.rows - 8 - 8 * (game.players - 1 - n)
        fr.text(4, y, speed, TEXT, shadow=SHADOW)
        if not on_road and not you["finished"]:
            fr.text(4 + fr.text_width(speed) + 8, y, "OFF ROAD: NOT COUNTING", RED, shadow=SHADOW)
    if units:
        car, controls = game.cars[0], game.controls[0]
        lines = (unit_lines(car, CAR.size, "your car Unit") + unit_lines(controls, CONTROLS.size, "controls Unit")
                 + unit_lines(game.race, RACE.size, "race Unit"))
        y0 = 70
        fr.rect(2, y0 - 3, fr.cols * 2 // 3, min(fr.rows - 12, y0 + 7 * len(lines)), box, 0.8)
        fr.lines(5, y0, [(line, TEXT if not line.startswith(" ") else DIM_TEXT) for line in lines],
                 fr.cols * 2 // 3 - 8)


def _minimap(fr, game, cars):
    """The whole circuit, small, at the bottom right, with every car on it."""
    size = max(30, min(fr.rows // 3, fr.cols // 4))
    picture = track_picture(game.track)
    at = (PAD + (np.arange(size) + 0.5) * SIDE / size).astype(int)
    small = picture[at][:, at]
    x0, y0 = fr.cols - size - 3, fr.rows - size - 3
    fr.rect(x0 - 1, y0 - 1, x0 + size + 1, y0 + size + 1, (8, 10, 20))
    fr.mask(x0, y0, np.ones((size, size), bool), small * 0.8)
    for n in reversed(range(len(cars))):
        c = cars[n]
        px, py = x0 + c["x"] / SIDE * size, y0 + c["y"] / SIDE * size
        r = 2.5 if n < game.players else 2
        fr.rect(px - r - 1, py - r - 1, px + r + 1, py + r + 1, (8, 10, 20))
        fr.rect(px - r, py - r, px + r, py + r, CAR_RGB[str(n + 1)])


def _results(game, cars, r, records):
    if game.players == 1:
        head = f"YOU FINISHED {ORDINAL[game.place()].upper()}" if cars[0]["finished"] else "RACE OVER"
    else:
        winner = min((1, 2), key=game.place)
        head = f"{game.names[winner - 1]} BEATS {game.names[2 - winner]}"
    lines = []
    for i, place in enumerate(PLACES):
        c = cars[r[place] - 1]
        done = f"{clock_text(c['finish'])}  {c['lap']} LAPS" if c["finished"] else f"{road_share(c, r):.0%}"
        lines.append(f"{i + 1}. {game.names[r[place] - 1]:<7} {done}")
    if game.players == 1 and records is not None:
        best = RECORDS.get(records, "racer_best")
        lines.append(f"RECORD {clock_text(best) if best else '-'} · WINS {RECORDS.get(records, 'racer_wins')}")
    lines += ["", "ENTER AGAIN · N NEW TRACK · M MENU"]
    return head, lines, YELLOW


async def play(pygame, surface=None, seed: int = 1, lengths: int = LENGTHS, frames: int | None = None,
         autopilot: bool = False, players: int | None = None, difficulty: str = "normal",
         audio=None, pads=None, touch=None) -> bool:
    """Race until Esc (True) or until the window is closed (False). With `surface`, draw into
    that window (the arcade's); `frames` stops after that many frames (screenshots, tests).
    Without `players`, a menu first asks for the players and the difficulty. `audio` plays the
    race's sounds (F8 mutes) and `pads` drive: the first pad is player 1, the second player 2."""
    if audio is None or pads is None:
        from unitpad import Gamepads
        from unitsound import Audio
        audio, pads = audio or Audio(pygame), pads or Gamepads(pygame)
    if touch is None:
        from unittouch import Touch
        touch = Touch(pygame, surface or pygame.display.get_surface())
    touch_race, touch_menu = _touch_layouts()
    menu = players is None
    players = players or 1
    game = Racer(seed, lengths, players, difficulty)
    win = Window(pygame, game, surface)
    clock = pygame.time.Clock()
    keys1 = {name: [getattr(pygame, k)] for name, k in ARROWS.items()}
    keys2 = {name: [getattr(pygame, k)] for name, k in WASD.items()}
    paused, frame = False, 0

    def new(seed_=None):
        nonlocal game
        win.game = game = Racer(game.seed if seed_ is None else seed_, lengths, players, difficulty)

    while frames is None or frame < frames:
        touch.layout(touch_menu if menu else touch_race)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            for action, value in touch.event(event):
                if action == "press" and value == "players" and menu:
                    players = 2 if players == 1 else 1
                    new()
            button = pads.event(event)
            if button == "back":
                return True
            if button == "start" and not menu:
                paused = not paused
            if button == "a" and menu:
                menu = False
                new()
            if event.type != pygame.KEYDOWN:
                continue
            if event.key in (pygame.K_ESCAPE, pygame.K_q):
                return True
            if event.key == pygame.K_F8:
                audio.toggle()
                continue
            if event.key == pygame.K_F2:
                SCREEN.toggle()
                continue
            if menu:                                   # choosing players and difficulty
                if event.key in (pygame.K_1, pygame.K_KP1, pygame.K_2, pygame.K_KP2):
                    players = 2 if event.key in (pygame.K_2, pygame.K_KP2) else 1
                    new()
                elif event.key in (pygame.K_LEFT, pygame.K_RIGHT):
                    step = 1 if event.key == pygame.K_RIGHT else -1
                    difficulty = LEVELS[(LEVELS.index(difficulty) + step) % len(LEVELS)]
                    new()
                elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                    menu = False
                    new()
                continue
            if event.key == pygame.K_p:
                paused = not paused
            elif event.key == pygame.K_u:
                win.units = not win.units
            elif event.key == pygame.K_TAB:
                autopilot = not autopilot
            elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                game.restart()
            elif event.key == pygame.K_n:
                new(game.seed + 1)
            elif event.key == pygame.K_m:
                menu, paused = True, False
        if menu:
            if not SCREEN.on:                          # unipixels draw the menu themselves
                win.menu(players, difficulty)
        else:
            pressed = pygame.key.get_pressed()
            held1 = {name for name, ks in keys1.items() if any(pressed[k] for k in ks)}
            held2 = {name for name, ks in keys2.items() if any(pressed[k] for k in ks)}
            held1 |= touch.held()                      # on a touch screen, player 1's buttons
            if players == 1:                           # alone, both sets of keys (and any pad) drive
                held1, held2 = held1 | held2 | pads.held(), set()
            else:
                held1, held2 = held1 | pads.held(0), held2 | pads.held(1)
            if not paused:
                before = snapshot(game)
                game.step(held1, autopilot, held2)
                audio.play(*sounds(before, snapshot(game)))
                win.records = game.record(win.records)
            if not SCREEN.on:                          # hidden under the unipixels: not drawn
                win.draw(autopilot, paused)
        if SCREEN.on:                                  # unipixels (F2): the race drawn onto the grid
            fr = Pixels(*SCREEN.native(*win.surface.get_size())[:2], BACKGROUND)
            pixels(fr, game, autopilot, paused, (players, difficulty) if menu else None, win.records, win.units)
            win.surface.fill((0, 0, 0))
            SCREEN.show(pygame, win.surface, fr)
        touch.draw()
        pygame.display.flip()
        frame += 1
        clock.tick(FPS)
        await asyncio.sleep(0)                         # a browser draws between frames
    return True


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--seed", type=int, default=1, help="which circuit")
    p.add_argument("--lengths", type=int, default=LENGTHS, choices=range(1, 6),
                   help="the race: circuit lengths of road to drive (off-road driving does not count)")
    p.add_argument("--players", type=int, choices=(1, 2), help="skip the menu: 1 or 2 players")
    p.add_argument("--difficulty", choices=LEVELS, default="normal", help="the computer drivers")
    p.add_argument("--screenshot", help="drive a few seconds on autopilot and save a picture (testing)")
    p.add_argument("--menu-shot", help="save a picture of the menu (testing)")
    args = p.parse_args(argv)
    import pygame
    pygame.init()
    if args.menu_shot:
        asyncio.run(play(pygame, None, args.seed, args.lengths, frames=3, difficulty=args.difficulty))
        pygame.image.save(pygame.display.get_surface(), args.menu_shot)
    elif args.screenshot:
        asyncio.run(play(pygame, None, args.seed, args.lengths, frames=7 * FPS, autopilot=True,
                         players=args.players or 1, difficulty=args.difficulty))
        pygame.image.save(pygame.display.get_surface(), args.screenshot)
    else:
        asyncio.run(play(pygame, None, args.seed, args.lengths, players=args.players, difficulty=args.difficulty))
    pygame.quit()


if __name__ == "__main__":
    main()
