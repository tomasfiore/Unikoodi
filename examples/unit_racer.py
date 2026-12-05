"""Unit Racer: a top-down race whose monitor, and every process behind it, is a Unit.

    pip install pygame-ce                      # or: pip install pygame
    python examples/unit_racer.py              # race three computer drivers over five laps
    python examples/unit_racer.py --seed 7     # another circuit (each seed is a new track)

Arrows or WASD drive (up: throttle, down: brake and reverse), Tab toggles the autopilot,
P pauses, U shows the process Units, Enter races again, N makes a new track, Esc quits.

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
monitor), its heading as a unorm turn, its speed, lap and progress counters, and bools.
"""
from __future__ import annotations

import argparse
import math
import time

import numpy as np
from unitgame import GLYPHS, RECORDS, Layout, load_records, save_records, unit_lines

from unikoodi import Unit
from unikoodi.cells import Colour

LEVELS = 4                        # base-5 digits per axis
SIDE = 5 ** LEVELS                # the monitor is 625 x 625 pixels...
DEPTH = 2 * LEVELS                # ...a depth-8 Unit
FPS = 30
DT = 1 / FPS
LAPS = 5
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
CAR_NAMES = ("you", "Blue", "Amber", "Violet")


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


# ---------------------------------------------------------------------------
# State Units
# ---------------------------------------------------------------------------

CAR = Layout(
    x=("count", 5), y=("count", 5),               # fifth-pixels: 0 .. 3124
    heading="unorm",                              # a turn: 0 .. 1
    speed=("signed", 1.0),                        # a share of top speed, reversing below 0
    power="unorm",                                # engine: 1 for you, a little less for the others
    lap=("count", 2), progress=("count", 4),      # laps done; nearest centre-line point
    armed="bool",                                 # past half distance this lap
    lap_start=("count", 7), best=("count", 5),    # in frames
    finished="bool", finish=("count", 7),
)
CONTROLS = Layout(up="bool", down="bool", left="bool", right="bool")
RACE = Layout(
    phase="int",                                  # 0 countdown, 1 racing, 2 you finished, 3 all done
    countdown=("count", 3), clock=("count", 7),   # frames
    laps="int",
    first="int", second="int", third="int", fourth="int",   # car numbers 1-4 by place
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


def grid_cars(line: Unit) -> list:
    """Car Units on the grid behind the line: you at the back, the strongest car in front."""
    points = line_points(line)
    cars = []
    for n in range(CARS):
        i = (POINTS - 7 - 6 * n) % POINTS
        ahead = points[(i + 2) % POINTS] - points[i - 2]
        angle = math.atan2(ahead[1], ahead[0])
        normal = np.array([-ahead[1], ahead[0]]) / np.hypot(*ahead)
        x, y = points[i] + normal * (8 if n % 2 else -8)
        power = 1.0 if n == CARS - 1 else (0.96, 0.92, 0.89)[n]
        cars.append(set_car(CAR.new(), x=x, y=y, angle=angle, progress=i, power=power))
    return cars[::-1]                              # car 1 (you) first


# ---------------------------------------------------------------------------
# Processes: input and drivers
# ---------------------------------------------------------------------------

def input_process(held: set) -> Unit:
    """Held keys ("up", "down", "left", "right") as a controls Unit."""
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
    corner = VMAX * c["power"] * max(0.42, 1 - 1.15 * bend)
    return CONTROLS.new(up=v < corner, down=v > corner + 25,
                        left=diff < -0.06, right=diff > 0.06)


# ---------------------------------------------------------------------------
# Process: physics
# ---------------------------------------------------------------------------

GRIP = {"r": 1.0, "l": 1.0, "f": 1.0, "c": 1.0, "k": 0.92, "w": 0.92, "g": 0.42, "h": 0.42, "s": 0.26}


def _progress(points: np.ndarray, x: float, y: float, last: int) -> int:
    window = (last + np.arange(-10, 31)) % POINTS
    d = np.hypot(points[window, 0] - x, points[window, 1] - y)
    return int(window[d.argmin()])


def physics_process(car: Unit, controls: Unit, track: Unit, line: Unit, race: Unit) -> Unit:
    """One frame of driving: throttle, brakes, steering, surface grip, trees, laps."""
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
    lap, armed, lap_start, best = c["lap"], c["armed"], c["lap_start"], c["best"]
    if abs(progress - POINTS // 2) < 30 and progress > c["progress"]:
        armed = True
    if armed and c["progress"] > POINTS - 60 and progress < 60:   # over the line, going forward
        lap, armed = lap + 1, False
        lap_time = r["clock"] - lap_start
        best = min(best, lap_time) if best else lap_time
        lap_start = r["clock"]
    return set_car(car, x=x, y=y, angle=angle, speed=v / VMAX, progress=progress, lap=lap,
                   armed=armed, lap_start=lap_start, best=min(best, 5 ** 5 - 1))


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
    """How far a car has come, in centre-line points (behind the line at the start is negative)."""
    c = CAR.read(car)
    if c["finished"]:
        return 1e9 - c["finish"]
    behind = not c["armed"] and c["progress"] > POINTS // 2
    return c["lap"] * POINTS + c["progress"] - (POINTS if behind else 0)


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
        if not c["finished"] and c["lap"] >= r["laps"]:
            car = CAR.set(car, finished=True, finish=clock)
        out.append(car)
    done = [CAR.get(c, "finished") for c in out]
    if phase == 1 and done[0]:
        phase = 2
    if phase >= 1 and (all(done) or (phase == 2 and clock - CAR.get(out[0], "finish") > 20 * FPS)):
        phase = 3
    order = sorted(range(len(out)), key=lambda n: -distance(out[n]))
    race = RACE.set(race, phase=phase, countdown=max(0, countdown), clock=clock,
                    **{place: n + 1 for place, n in zip(PLACES, order)})
    return race, out


def new_race(laps: int = LAPS) -> Unit:
    return RACE.new(phase=0, countdown=3 * FPS + 20, laps=laps, first=1, second=2, third=3, fourth=4)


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

    def __init__(self, seed: int = 1, laps: int = LAPS):
        self.seed, self.laps = seed, laps
        self.stats: dict = {}
        self.track, self.line = self._run("track", track_process, seed)
        self.restart()

    def restart(self):
        self.cars = grid_cars(self.line)
        self.controls = [CONTROLS.new() for _ in self.cars]
        self.race = new_race(self.laps)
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

    def step(self, held: set, autopilot: bool = False):
        """One frame: every process once."""
        you = self._run("input", input_process, held)
        drivers = [self._run("driver", driver_process, car, self.line, self.cars, self.track)
                   for car in self.cars[1:]]
        if autopilot:
            you = driver_process(self.cars[0], self.line, self.cars, self.track)
        self.controls = [you] + drivers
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

    def record(self, records: Unit) -> Unit:
        """Once you finish: your best race time and wins in the arcade records Unit."""
        if self.recorded or not CAR.get(self.cars[0], "finished"):
            return records
        self.recorded = True
        finish = CAR.get(self.cars[0], "finish")
        best = RECORDS.get(records, "racer_best")
        records = RECORDS.set(records, racer_best=min(best, finish) if best else finish)
        if self.place() == 1:
            records = RECORDS.set(records, racer_wins=RECORDS.get(records, "racer_wins") + 1)
        save_records(records)
        return records


def clock_text(frames: int) -> str:
    s = frames / FPS
    return f"{int(s // 60)}:{s % 60:04.1f}"


# ---------------------------------------------------------------------------
# The window
# ---------------------------------------------------------------------------

MARGIN, PANEL = 20, 300                   # PANEL: the side panel's width in a window of our own
BACKGROUND, INK, DIM = (10, 13, 22), (214, 220, 234), (120, 130, 152)
HELD = {"up": ("K_UP", "K_w"), "down": ("K_DOWN", "K_s"), "left": ("K_LEFT", "K_a"), "right": ("K_RIGHT", "K_d")}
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
        self.panel = surface.get_width() - SIDE - 3 * MARGIN
        path = pygame.font.match_font("dejavusansmono") or pygame.font.match_font("monospace")
        self.font, self.small = pygame.font.Font(path, 17), pygame.font.Font(path, 13)
        self.big = pygame.font.Font(path, 30)
        self.big.set_bold(True)
        self.lut = palette_lut()
        self.units = False
        self.records = load_records()

    def text(self, x, y, s, font=None, colour=INK):
        self.surface.blit((font or self.font).render(s, True, colour), (x, y))

    def draw(self, autopilot: bool, paused: bool):
        pg, g, s = self.pg, self.game, self.surface
        s.fill(BACKGROUND)
        picture = pg.surfarray.make_surface(monitor_picture(g.monitor, self.lut).swapaxes(0, 1))
        s.blit(picture, (MARGIN, MARGIN))
        pg.draw.rect(s, (60, 72, 104), (MARGIN - 3, MARGIN - 3, SIDE + 6, SIDE + 6), 2, border_radius=6)
        x0, y = SIDE + 2 * MARGIN, MARGIN
        you, r = car_values(g.cars[0]), RACE.read(g.race)
        self.text(x0, y, "UNIT RACER", self.big, COLOURS["3"])
        y += 42
        self.text(x0, y, f"lap {min(you['lap'] + 1, r['laps'])}/{r['laps']}   {ORDINAL[g.place()]} of {CARS}")
        y += 24
        self.text(x0, y, f"time  {clock_text(r['clock'])}")
        y += 22
        self.text(x0, y, f"best  {clock_text(you['best']) if you['best'] else '-'}")
        y += 26
        bar = int((self.panel - 10) * min(1, abs(you["speed"])))
        pg.draw.rect(s, (40, 48, 70), (x0, y, self.panel - 10, 10), border_radius=4)
        pg.draw.rect(s, COLOURS["1"], (x0, y, bar, 10), border_radius=4)
        self.text(x0, y + 14, f"{abs(you['speed']) * VMAX:5.0f} px/s{'  autopilot' if autopilot else ''}",
                  self.small, DIM)
        y += 40
        for place in PLACES:
            n = r[place]
            c = car_values(g.cars[n - 1])
            pg.draw.rect(s, COLOURS[str(n)], (x0, y + 4, 12, 12), border_radius=3)
            done = clock_text(c["finish"]) if c["finished"] else f"lap {min(c['lap'] + 1, r['laps'])}"
            self.text(x0 + 20, y, f"{ORDINAL[PLACES.index(place) + 1]} {CAR_NAMES[n - 1]:<7}{done:>9}",
                      self.small)
            y += 19
        y += 12
        if self.units:
            self._units(x0, y)
        else:
            self._processes(x0, y)
        help_y = SIDE + MARGIN - 52
        self.text(x0, help_y, "arrows/WASD drive · Tab autopilot", self.small, DIM)
        self.text(x0, help_y + 17, "P pause · U Units · N new track", self.small, DIM)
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
        box.center = (MARGIN + SIDE // 2, MARGIN + SIDE // 2)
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
        lines = [f"you finished {ORDINAL[g.place()]}" if CAR.get(g.cars[0], "finished") else "race over"]
        for i, place in enumerate(PLACES):
            c = car_values(g.cars[r[place] - 1])
            lines.append(f"{i + 1}. {CAR_NAMES[r[place] - 1]:<7} {clock_text(c['finish']) if c['finished'] else '…'}")
        best = RECORDS.get(self.records, "racer_best")
        lines.append(f"record {clock_text(best) if best else '-'} · wins {RECORDS.get(self.records, 'racer_wins')}")
        lines.append("Enter again · N new track")
        self._banner(lines)


def play(pygame, surface=None, seed: int = 1, laps: int = LAPS, frames: int | None = None,
         autopilot: bool = False) -> bool:
    """Race until Esc (True) or until the window is closed (False). With `surface`, draw into
    that window (the arcade's); `frames` stops after that many frames (screenshots, tests)."""
    game = Racer(seed, laps)
    win = Window(pygame, game, surface)
    clock = pygame.time.Clock()
    keys = {name: [getattr(pygame, k) for k in ks] for name, ks in HELD.items()}
    paused, frame = False, 0
    while frames is None or frame < frames:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    return True
                if event.key == pygame.K_p:
                    paused = not paused
                elif event.key == pygame.K_u:
                    win.units = not win.units
                elif event.key == pygame.K_TAB:
                    autopilot = not autopilot
                elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                    game.restart()
                elif event.key == pygame.K_n:
                    win.game = game = Racer(game.seed + 1, game.laps)
        pressed = pygame.key.get_pressed()
        held = {name for name, ks in keys.items() if any(pressed[k] for k in ks)}
        if not paused:
            game.step(held, autopilot)
            win.records = game.record(win.records)
        win.draw(autopilot, paused)
        pygame.display.flip()
        frame += 1
        clock.tick(FPS)
    return True


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--seed", type=int, default=1, help="which circuit")
    p.add_argument("--laps", type=int, default=LAPS, choices=range(1, 6))
    p.add_argument("--screenshot", help="drive a few seconds on autopilot and save a picture (testing)")
    args = p.parse_args(argv)
    import pygame
    pygame.init()
    if args.screenshot:
        play(pygame, None, args.seed, args.laps, frames=7 * FPS, autopilot=True)
        pygame.image.save(pygame.display.get_surface(), args.screenshot)
    else:
        play(pygame, None, args.seed, args.laps)
    pygame.quit()


if __name__ == "__main__":
    main()
