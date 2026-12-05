"""Unit Cubes: two 25 x 25 x 25 cubes — two depth-6 Units — that live and fight side by side.

Each cube is one Unit of 15 625 cells laid out like the viewer's cube (tree layout: path
digits a.b.c.d.e.f -> x = 5a+d, y = 5b+e, z = 5c+f, so every 5 x 5 x 5 block is one
125-cell branch). A cell is " " (empty), "a" (a cell of species A) or "b" (species B).

Every tick reads both Units, runs one generation of a 3D cellular automaton over the 26
neighbours of every cell, and writes two new Units. The cubes touch: cube A's right face
(x = 24) lies against cube B's left face (x = 0), so neighbourhoods reach across and the
two Units interact there:

* birth   an empty cell with 4 or 5 live neighbours comes alive, as species A or B with odds
          set by its A and B neighbours, each weighted by that species' current strength
* death   a live cell with fewer than 5 or more than 10 live neighbours dies
* capture a live cell whose weighted enemies outnumber its own kind 1.5 : 1 changes sides
          (with probability 0.35 per tick), so the border between the species moves
* tide    the strengths swing slowly (A strong, then B strong, period TIDE_PERIOD ticks):
          the border sweeps through the shared face into one cube and back into the other
* sparks  now and then an empty cell lights up as its cube's own species

Uncoupled (C), each cube is a world of its own and nothing crosses.

    python examples/unit_cubes.py            # the window (pygame + numpy: the [games] extra)
    python examples/unit_cubes.py --ticks 50 # no window: print what the Units do

Window keys: drag to rotate, wheel to zoom, ↓ / ↑ peel layers off the top (to see inside),
space pause, C couple / uncouple the cubes, T tide on / off, 1 / 2 drop an invasion of B
into A / A into B, R restart, +/- speed, S save both Units (.unit files), Q quit.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from unikoodi import Unit  # noqa: E402

N = 25                                   # cells per edge: 25**3 = 5**6, one depth-6 Unit
CELLS = N ** 3
EMPTY, A, B = 0, 1, 2
CHARS = np.frombuffer(b" ab", dtype=np.uint8)
BIRTH = (4, 5)                           # live neighbours that bring an empty cell to life
SURVIVE = tuple(range(5, 11))            # live neighbours a live cell needs to stay alive
CAPTURE, CAPTURE_P = 1.5, 0.35           # weighted enemies : own kind that turns a cell, and how often
TIDE, TIDE_PERIOD = 1.0, 240             # strength swing: A's weight is e**(TIDE sin), B's e**(-TIDE sin)
SPARK = 0.0006                           # chance per empty cell and tick of a spark


def _layout():
    """Cell index i -> (x, y, z) in the tree layout, as index arrays."""
    i = np.arange(CELLS)
    d = [(i // 5 ** (5 - k)) % 5 for k in range(6)]            # path digits a..f
    return 5 * d[0] + d[3], 5 * d[1] + d[4], 5 * d[2] + d[5]


X, Y, Z = _layout()
_CODE = np.zeros(256, dtype=np.int8)
_CODE[ord("a")], _CODE[ord("b")] = A, B


def to_grid(unit: Unit) -> np.ndarray:
    """A depth-6 Unit as a 25 x 25 x 25 grid of EMPTY / A / B."""
    codes = np.frombuffer(unit.text.ljust(N ** 3).encode("ascii"), dtype=np.uint8)
    grid = np.zeros((N, N, N), dtype=np.int8)
    grid[X, Y, Z] = _CODE[codes]
    return grid


def to_unit(grid: np.ndarray) -> Unit:
    """The grid as a depth-6 Unit (cell order = path order)."""
    return Unit.from_chars(CHARS[grid[X, Y, Z]].tobytes().decode("ascii"))  # one cell per character


def _neighbours(mask: np.ndarray) -> np.ndarray:
    """For every cell, how many of its 26 neighbours are set (no wrap-around)."""
    p = np.pad(mask.astype(np.int8), 1)
    sx, sy, sz = mask.shape
    total = np.zeros(mask.shape, dtype=np.int8)
    for dx in (0, 1, 2):
        for dy in (0, 1, 2):
            for dz in (0, 1, 2):
                if (dx, dy, dz) != (1, 1, 1):
                    total += p[dx:dx + sx, dy:dy + sy, dz:dz + sz]
    return total


def tide(t: float) -> float:
    """The strength swing at tick t: > 0 favours A, < 0 favours B."""
    return TIDE * math.sin(2 * math.pi * t / TIDE_PERIOD)


def step(a: Unit, b: Unit, coupled: bool = True, rng=None, t: float = 0.0) -> tuple:
    """One generation for both cubes at tide phase t: (new a, new b, cells living in the other cube)."""
    rng = rng or np.random.default_rng()
    ga, gb = to_grid(a), to_grid(b)
    world = np.concatenate([ga, gb], axis=0)                 # one 50 x 25 x 25 world: A | B
    if coupled:
        na, nb = _neighbours(world == A), _neighbours(world == B)
    else:                                                    # two separate worlds
        na = np.concatenate([_neighbours(ga == A), _neighbours(gb == A)], axis=0)
        nb = np.concatenate([_neighbours(ga == B), _neighbours(gb == B)], axis=0)
    live = na + nb
    wa, wb = na * math.exp(tide(t)), nb * math.exp(-tide(t))  # neighbours weighted by strength
    new = np.zeros_like(world)
    empty = world == EMPTY
    born = empty & np.isin(live, BIRTH)
    as_a = rng.random(world.shape) * (wa + wb) < wa
    new[born] = np.where(as_a, A, B)[born]
    alive = ~empty & np.isin(live, SURVIVE)
    keep = world.copy()
    turn = rng.random(world.shape) < CAPTURE_P
    keep[alive & (world == A) & (wb > wa * CAPTURE) & turn] = B
    keep[alive & (world == B) & (wa > wb * CAPTURE) & turn] = A
    new[alive] = keep[alive]
    sparks = empty & ~born & (rng.random(world.shape) < SPARK)
    home = np.zeros_like(world)
    home[:N], home[N:] = A, B
    new[sparks] = home[sparks]
    na_, nb_ = new[:N], new[N:]
    crossed = int((na_ == B).sum() + (nb_ == A).sum())       # cells living in the other's cube
    return to_unit(na_), to_unit(nb_), crossed


def seed(rng, density: float = 0.3) -> tuple:
    """Cube A full of species A, cube B full of species B, at random."""
    ga = np.where(rng.random((N, N, N)) < density, A, EMPTY).astype(np.int8)
    gb = np.where(rng.random((N, N, N)) < density, B, EMPTY).astype(np.int8)
    return to_unit(ga), to_unit(gb)


def invade(target: Unit, species: int, rng, radius: float = 5.5) -> Unit:
    """Drop a ball of `species` somewhere into a cube."""
    g = to_grid(target)
    c = rng.integers(radius, N - radius, 3)
    xx, yy, zz = np.ogrid[:N, :N, :N]
    ball = (xx - c[0]) ** 2 + (yy - c[1]) ** 2 + (zz - c[2]) ** 2 <= radius ** 2
    g[ball & (rng.random((N, N, N)) < 0.7)] = species
    return to_unit(g)


def census(a: Unit, b: Unit) -> dict:
    """What the two Units hold, and how alike they are as Units."""
    ta, tb = a.text, b.text
    return {"A in a": ta.count("a"), "B in a": ta.count("b"), "A in b": tb.count("a"), "B in b": tb.count("b"),
            "distance": a.distance(b), "similarity": [round(s, 2) for s in a.level_similarity(b)]}


# ---------------------------------------------------------------------------
# The window
# ---------------------------------------------------------------------------
COLOURS = {A: np.array([255, 150, 40]), B: np.array([40, 200, 255])}
W, H = 1180, 720


def _rotation(yaw: float, pitch: float) -> np.ndarray:
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    return rx @ ry


SHADES = 24                              # depth shading levels


class Painter:
    """Draws cells as small shaded squares, far to near, with pygame's batched blits."""

    def __init__(self, pygame):
        self.pygame, self.tiles, self.size = pygame, None, None

    def _tiles(self, size: int):
        """Square tiles per species, shade and glow: tiles[species][glow][shade]."""
        if size != self.size:
            pg, self.size, self.tiles = self.pygame, size, {}
            for sp, base in COLOURS.items():
                self.tiles[sp] = []
                for lit in (False, True):
                    row = []
                    for k in range(SHADES):
                        c = base * (0.35 + 0.65 * k / (SHADES - 1))
                        c = np.minimum(255, c * 1.6 + 60) if lit else c
                        t = pg.Surface((size, size))
                        t.fill(tuple(int(v) for v in c))
                        row.append(t)
                    self.tiles[sp].append(row)
        return self.tiles

    def draw(self, screen, grids, yaw, pitch, gap, scale, glow):
        """Both cubes' live cells; returns the rotation for the edges."""
        R = _rotation(yaw, pitch)
        pts, cols = [], []
        for k, g in enumerate(grids):
            idx = np.nonzero(g)
            xyz = np.stack(idx, 1).astype(float) - (N - 1) / 2
            xyz[:, 0] += (k - 0.5) * (N + gap)               # A on the left, B on the right
            pts.append(xyz)
            cols.append(g[idx])
        p = np.concatenate(pts) @ R.T
        if not len(p):
            return R
        species = np.concatenate(cols)
        lit = np.zeros(len(p), dtype=bool)
        if glow is not None and len(glow):                   # cells that just changed: brighter
            lit[glow] = True
        depth = p[:, 2]
        shade = np.clip(((N * 1.2 - depth) / (N * 2.4) * (SHADES - 1)).astype(int), 0, SHADES - 1)
        size = max(2, int(scale * 0.8))
        sx = (W / 2 + p[:, 0] * scale - size / 2).astype(int)
        sy = (H / 2 + 30 + p[:, 1] * scale - size / 2).astype(int)
        order = np.argsort(-depth)                           # far first: near cells paint over
        tiles = self._tiles(size)
        screen.blits([(tiles[s][g][d], (x, y)) for s, g, d, x, y in zip(
            species[order].tolist(), lit[order].tolist(), shade[order].tolist(),
            sx[order].tolist(), sy[order].tolist())], doreturn=False)
        return R


def _edges(R, k, gap, scale):
    """The 12 edges of cube k on screen."""
    h = N / 2
    corners = np.array([[x, y, z] for x in (-h, h) for y in (-h, h) for z in (-h, h)], dtype=float)
    corners[:, 0] += (k - 0.5) * (N + gap)
    s = corners @ R.T
    pts = [(W / 2 + c[0] * scale, H / 2 + 30 + c[1] * scale) for c in s]
    return [(pts[i], pts[j]) for i in range(8) for j in range(i + 1, 8)
            if bin(i ^ j).count("1") == 1]


def window(seed_value: int | None):
    import pygame

    rng = np.random.default_rng(seed_value)
    pygame.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("Unit Cubes — two depth-6 Units interacting")
    font = pygame.font.SysFont("monospace", 15)
    painter = Painter(pygame)
    a, b = seed(rng)
    yaw, pitch, gap, scale = 0.6, -0.45, 6.0, 12.0
    coupled, paused, rate, tides = True, False, 8.0, True    # rate: generations per second
    phase = float(rng.integers(TIDE_PERIOD))                 # where in the tide the run starts
    tick, crossed, last_step, drag, cut = 0, 0, 0.0, None, 0  # cut: top layers hidden (↑/↓)
    prev = (to_grid(a), to_grid(b))
    stats = census(a, b)
    clock = pygame.time.Clock()
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                return
            if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                drag = e.pos
            elif e.type == pygame.MOUSEBUTTONUP and e.button == 1:
                drag = None
            elif e.type == pygame.MOUSEMOTION and drag:
                yaw += (e.pos[0] - drag[0]) * 0.01
                pitch = max(-1.5, min(1.5, pitch - (e.pos[1] - drag[1]) * 0.01))
                drag = e.pos
            elif e.type == pygame.MOUSEWHEEL:
                scale = max(5.0, min(24.0, scale + e.y))
            elif e.type == pygame.KEYDOWN:
                k = e.unicode.lower()
                if k == "q" or e.key == pygame.K_ESCAPE:
                    return
                if k == " ":
                    paused = not paused
                elif k == "c":
                    coupled = not coupled
                elif k == "t":
                    tides = not tides
                elif e.key == pygame.K_DOWN:
                    cut = min(N - 1, cut + 1)
                elif e.key == pygame.K_UP:
                    cut = max(0, cut - 1)
                elif k == "1":
                    a = invade(a, B, rng)
                elif k == "2":
                    b = invade(b, A, rng)
                elif k == "r":
                    a, b, tick = *seed(rng), 0
                elif k in "+=":
                    rate = min(30.0, rate * 1.5)
                elif k == "-":
                    rate = max(0.5, rate / 1.5)
                elif k == "s":
                    for name, u in (("cube_a.unit", a), ("cube_b.unit", b)):
                        u.save(name)
        if not drag:
            yaw += 0.003
        now = time.monotonic()
        if not paused and now - last_step >= 1 / rate:
            a, b, crossed = step(a, b, coupled, rng, phase + tick if tides else 0.0)
            tick, last_step = tick + 1, now
            stats = census(a, b)
        grids = tuple(to_grid(u) for u in (a, b))
        for g in grids:
            g[:, :cut] = EMPTY                               # the cut: peel layers off the top
        # live cells that changed since the last frame, as indices into render's joined cell list
        live = [g[np.nonzero(g)] != p[np.nonzero(g)] for g, p in zip(grids, prev)]
        glow = np.nonzero(np.concatenate(live))[0]
        prev = grids
        screen.fill((12, 14, 20))
        R = painter.draw(screen, grids, yaw, pitch, gap if coupled else gap * 2.5, scale, glow)
        for k in (0, 1):
            colour = (120, 90, 50) if k == 0 else (50, 100, 130)
            for p1, p2 in _edges(R, k, gap if coupled else gap * 2.5, scale):
                pygame.draw.aaline(screen, colour, p1, p2)
        lines = [
            f"tick {tick}   {'PAUSED' if paused else f'{rate:.1f} gen/s'}   "
            f"{'COUPLED: the faces touch' if coupled else 'UNCOUPLED: two separate worlds'}   "
            + (f"tide {'A' if tide(phase + tick) > 0 else 'B'} {abs(tide(phase + tick)):.2f}" if tides else "tide off"),
            f"cube a (left):  A {stats['A in a']:5}  B {stats['B in a']:5}      "
            f"cube b (right): A {stats['A in b']:5}  B {stats['B in b']:5}      "
            f"living in the other cube: {crossed}",
            f"Unit distance {stats['distance']:5} of {CELLS}   level similarity "
            + " ".join(f"{s:.2f}" for s in stats["similarity"]) + (f"   cut {cut} layers" if cut else ""),
            "drag rotate · wheel zoom · ↑↓ cut · space pause · C couple · T tide · 1/2 invade · R restart"
            " · +/- speed · S save · Q quit",
        ]
        for i, line in enumerate(lines):
            screen.blit(font.render(line, True, (200, 205, 215) if i < 3 else (110, 130, 170)), (12, 10 + 19 * i))
        pygame.display.flip()
        clock.tick(60)


def headless(ticks: int, seed_value: int | None):
    rng = np.random.default_rng(seed_value)
    a, b = seed(rng)
    phase = float(rng.integers(TIDE_PERIOD))
    for t in range(ticks + 1):
        if t % max(1, ticks // 10) == 0:
            s = census(a, b)
            print(f"tick {t:4}  a: A {s['A in a']:5} B {s['B in a']:5}   b: A {s['A in b']:5} B {s['B in b']:5}"
                  f"   distance {s['distance']}   similarity {s['similarity']}")
        a, b, _ = step(a, b, True, rng, phase + t)


def cli():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--ticks", type=int, help="run this many generations without a window and print them")
    p.add_argument("--seed", type=int, help="random seed")
    args = p.parse_args()
    if args.ticks:
        headless(args.ticks, args.seed)
    else:
        window(args.seed)


if __name__ == "__main__":
    cli()
