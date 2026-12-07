"""Unit Breaker: a slate at the bottom, a wall of blocks in the top half, and everything a Unit.

* The **field** is a depth-10 Unit of 3125 x 3125 cells, path (y1, x1, y2, x2, ..., y5, x5)
  (see unitgame.py); the game measures it in 25 x 25 game units of 125 x 125 cells. A block
  is 625 x 125 cells: exactly the branch under (y1, x1, y2), one slice of the Unit.
* The **blocks** are a depth-3 Unit of 125 int cells, path (y1, x1, y2): the field's own
  tree with its last level cut off, one cell per block slot. A cell holds the block's
  hit points 0-5; 0 means gone.
* The **sparks** are a second Unit of the same shape: how long each slot still flashes
  (a hit block) or crumbles (a broken one), 0-5.
* The **game state** is one Unit of typed cells: positions as five base-5 digit cells (a cell
  coordinate), velocities as unorm cells, lives and level as int cells (at most 5 each,
  so five levels and five lives), the score as six base-5 digits, the combo as two.

Blocks hit one after another without the ball touching the slate score more: the second
counts double, the third triple, up to five times.
* The **records** (best score and level) are a Unit saved as a .unit file between games.

    python examples/unit_breaker.py            # menu: play, or watch the computer
    python examples/unit_breaker.py --demo     # the computer plays, printed frames

Keys: ←/→ or A/D move the slate, space launches the ball (towards the way the slate is
moving), P pauses, U shows the Units, Q goes back to the menu / quits.

**The slate moves to the cell.** Its position is a cell coordinate, 1/125 of a game unit (one
cell of the 3125-wide field), and every way of moving it uses that: a tap of an arrow key moves
it one cell, and holding the key speeds it up x1.6 a frame up to full speed (about a third of
a second); in the arcade the mouse steers it (about two cells per screen pixel) and the mouse
wheel nudges it a single cell per notch.
"""
from __future__ import annotations

import argparse
import math
import random

import numpy as np
from unitgame import (
    PANEL,
    RECORDS,
    SCALE,
    SIDE,
    Canvas,
    Layout,
    branch_template,
    field_rows,
    load_records,
    pressed,
    run,
    save_records,
    unit_lines,
)
from unitpixel import BLUE, CYAN, DIM_TEXT, GREEN, MAGENTA, RED, SHADOW, TEXT, YELLOW

from unikoodi import Unit

FPS = 30
SLATE, SLATE_Y = 5, SIDE - 2          # slate width and row
RADIUS = 0.45                         # the ball, in game units; (ball_x, ball_y) is its square's corner
MAX_COMBO = 5
MAX_ANGLE = 1.05                      # radians from vertical at the slate's edge
SLATE_SPEED, HOLD = 0.9, 5             # game units per frame at full speed; frames a key press lasts
CELL = 1 / SCALE                       # one field cell: the slate's finest step
RAMP = 1.6                             # a held key's step grows this much a frame, from one cell
POINTER_SPEED = 1.5                    # how fast the slate follows the mouse, game units per frame
EXACT = "exact"                        # in keys: held keys are reported every frame (the arcade)
START_LIVES, MAX_LIVES = 3, 5
LEVEL_BONUS, WIN_BONUS = 10, 50       # points per life left when a level / the game is cleared
TITLE, PLAYING, PAUSED, OVER, WON = range(5)
LOST, CLEARED = 1, 2                  # what the border is flashing for

# Hit points per block, rows 2-11 (the top half), five blocks per row. Five levels: a level
# number lives in an int cell, which holds 0-5.
LEVELS = [
    ["00000", "00000", "11111", "11111", "22222", "22222", "33333", "33333", "00000", "00000"],
    ["00100", "01210", "12321", "23432", "34543", "23432", "12321", "01210", "00100", "00000"],
    ["50505", "05050", "40404", "04040", "30303", "03030", "20202", "02020", "10101", "01010"],
    ["55555", "44444", "04440", "03330", "00200", "00200", "11111", "11111", "00000", "00000"],
    ["55555", "51115", "51215", "51115", "55055", "00000", "22222", "22222", "11111", "11111"],
]
FIRST_ROW = 2

STATE = Layout(
    screen="int", auto="bool", show="int",
    ball_x="pos", ball_y="pos", vx=("signed", 1.0), vy=("signed", 1.0),
    trail_x="pos", trail_y="pos", trail2_x="pos", trail2_y="pos",
    slate="pos", hold="int", leftward="bool", aim=("signed", 2.0),
    ramp=("count", 2), pointer="pos", follow="bool",   # a held key's speed-up; the mouse's target
    stuck="bool", lives="int", level="int", score=("count", 6), hits=("count", 2),
    flash=("count", 3), alert=("count", 2), alert_kind="int", tick="bool", new_best="bool",
    combo=("count", 2),
)
get, put = STATE.get, STATE.set


# ---------------------------------------------------------------------------
# Blocks and sparks: depth-3 Units, one int cell per five-cell block slot
# ---------------------------------------------------------------------------

def block_path(x: int, y: int) -> tuple:
    """The blocks-Unit path of the block covering field cell (x, y): the field path minus x2."""
    return (y // 5, x // 5, y % 5)


def empty_slots() -> Unit:
    return Unit.from_values([0] * 125)


def level_blocks(level: int) -> Unit:
    blocks = empty_slots()
    for row, line in enumerate(LEVELS[level]):
        for column, hp in enumerate(line):
            if hp != "0":
                blocks = blocks.with_value(block_path(5 * column, FIRST_ROW + row), int(hp))
    return blocks


def block_at(blocks: Unit, x: int, y: int) -> int:
    return blocks.value(block_path(x, y)) if 0 <= x < SIDE and 0 <= y < SIDE else 0


def blocks_left(blocks: Unit) -> int:
    return sum(1 for v in blocks.values(padded=False) if v)


def fade(sparks: Unit) -> Unit:
    return sparks.map(lambda v: max(0, v - 1))


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------

MIN_SPEED, MAX_SPEED = 0.48, 0.9     # game units per frame; below 1, so the ball never skips a cell


def speed_for(s: Unit) -> float:
    return min(MAX_SPEED, MIN_SPEED + 0.035 * get(s, "level") + 0.008 * min(get(s, "hits"), 25))


def new_game(records: Unit, auto: bool = False, show: int = 0, screen: int = PLAYING) -> tuple:
    s = STATE.new(screen=screen, auto=auto, show=show, slate=(SIDE - SLATE) / 2,
                  lives=START_LIVES, level=0)
    return start_ball(s), level_blocks(0), empty_slots(), records


def start_ball(s: Unit) -> Unit:
    return put(s, stuck=True, hits=0, combo=0, flash=FPS * 2)


def launch(s: Unit, direction: int = 0) -> Unit:
    """Off the slate: straight up give or take a little, leaning the way the slate moves."""
    angle = random.uniform(-0.3, 0.3) + 0.45 * direction
    speed = speed_for(s)
    return put(s, stuck=False, vx=speed * math.sin(angle), vy=-speed * math.cos(angle))


def hit(s: Unit, blocks: Unit, sparks: Unit, x: int, y: int) -> tuple:
    """One hit on the block covering cell (x, y); points times the combo."""
    path = block_path(x, y)
    hp = blocks.value(path) - 1
    combo = min(MAX_COMBO, get(s, "combo") + 1)
    s = put(s, score=get(s, "score") + (6 if hp == 0 else 1) * combo, combo=combo)
    return s, blocks.with_value(path, hp), sparks.with_value(path, 5)


def _touching(blocks: Unit, lead: float, a: float, b: float, across: bool):
    """The first block cell at the ball's leading edge `lead`, between `a` and `b` along it."""
    for t in (a, b):
        x, y = (int(lead), int(t)) if across else (int(t), int(lead))
        if block_at(blocks, x, y):
            return x, y
    return None


def physics(s: Unit, blocks: Unit, sparks: Unit) -> tuple:
    for name in ("flash", "alert"):
        if get(s, name):
            s = put(s, **{name: get(s, name) - 1})
    s = put(s, tick=not get(s, "tick"))
    if get(s, "tick"):
        sparks = fade(sparks)                           # sparks last ten ticks at most
    if get(s, "stuck"):
        x, y = get(s, "slate") + SLATE / 2 - 0.5, SLATE_Y - 1       # resting on the slate
        return put(s, ball_x=x, ball_y=y, trail_x=x, trail_y=y, trail2_x=x, trail2_y=y), blocks, sparks
    x, y, vx, vy = (get(s, k) for k in ("ball_x", "ball_y", "vx", "vy"))
    s = put(s, trail2_x=get(s, "trail_x"), trail2_y=get(s, "trail_y"), trail_x=x, trail_y=y)

    # The ball is a disc in a unit square whose corner is (x, y). It hits a block when its
    # leading edge enters one, anywhere along that edge (both cells it spans are looked at).
    low, high = 0.5 - RADIUS, 0.5 + RADIUS - 1e-6
    nx = x + vx                                         # across
    if nx < 0:
        nx, vx = -nx, -vx
    elif nx >= SIDE - 1:
        nx, vx = 2 * (SIDE - 1) - nx - 1e-3, -vx
    else:
        lead = nx + (high if vx > 0 else low)
        if int(lead) != int(x + (high if vx > 0 else low)):
            cell = _touching(blocks, lead, y + low, y + high, across=True)
            if cell:
                s, blocks, sparks = hit(s, blocks, sparks, *cell)
                nx, vx = x, -vx
    ny = y + vy                                         # up and down
    bounced = False
    if ny < 0:
        ny, vy = -ny, -vy
    elif ny < SIDE - 1:
        lead = ny + (high if vy > 0 else low)
        if int(lead) != int(y + (high if vy > 0 else low)):
            cell = _touching(blocks, lead, nx + low, nx + high, across=False)
            if cell:
                s, blocks, sparks = hit(s, blocks, sparks, *cell)
                ny, vy, bounced = y, -vy, True
    slate = get(s, "slate")
    centre = nx + 0.5
    # "<=": positions are stored to the cell, so the ball can land exactly on the slate's row
    if vy > 0 and y <= SLATE_Y - 1 <= ny and slate - 0.5 <= centre <= slate + SLATE + 0.5:
        offset = max(-1.0, min(1.0, (centre - (slate + SLATE / 2)) / (SLATE / 2)))
        s = put(s, hits=get(s, "hits") + 1, combo=0, aim=random.uniform(-2, 2))
        # A whisker of randomness, so the ball never settles into one endless path.
        speed, angle = speed_for(s), offset * MAX_ANGLE + random.uniform(-0.04, 0.04)
        vx, vy, ny = speed * math.sin(angle), -speed * math.cos(angle), SLATE_Y - 1.01
    if not bounced and ny >= SIDE:                      # lost the ball
        lives = get(s, "lives") - 1
        s = put(s, lives=lives, alert=FPS, alert_kind=LOST)
        if lives:
            return start_ball(s), blocks, sparks
        if get(s, "screen") == PLAYING:
            return put(s, screen=OVER), blocks, sparks
        return new_game(None, True, get(s, "show"), TITLE)[:3]   # the menu's game restarts
    s = put(s, ball_x=nx, ball_y=ny, vx=vx, vy=vy)
    if not blocks_left(blocks):                         # level cleared
        level, lives = get(s, "level") + 1, get(s, "lives")
        if level == len(LEVELS):
            if get(s, "screen") != PLAYING:
                return new_game(None, True, get(s, "show"), TITLE)[:3]
            return put(s, screen=WON, score=get(s, "score") + WIN_BONUS * lives), blocks, sparks
        s = put(s, level=level, lives=min(MAX_LIVES, lives + 1), alert=FPS, alert_kind=CLEARED,
                score=get(s, "score") + LEVEL_BONUS * lives)
        return start_ball(s), level_blocks(level), empty_slots()
    return s, blocks, sparks


def aim_at(s: Unit, blocks: Unit) -> float:
    """Where on the slate (units from its centre) the ball should land to fly at a block: the
    lowest block nearest the ball, which is usually the one in reach. Walls are not used."""
    targets = [(x, y) for x in range(0, SIDE, 5) for y in range(SIDE) if block_at(blocks, x, y)]
    if not targets:
        return 0.0
    bx = get(s, "ball_x") + 0.5
    tx, ty = max(targets, key=lambda t: (t[1], -abs(t[0] + 2.5 - bx)))
    angle = math.atan2(tx + 2.5 - bx, SLATE_Y - ty - 1)
    offset = max(-0.9, min(0.9, angle / MAX_ANGLE))
    return offset * SLATE / 2


def computer(s: Unit, blocks: Unit | None = None) -> Unit:
    """Keeps the slate under the ball, aiming it at a block when it knows where they are
    (otherwise at a random offset); launches by itself."""
    if get(s, "stuck"):
        return launch(s) if get(s, "flash") < FPS else s
    if blocks is not None and get(s, "vy") > 0 and get(s, "ball_y") > SIDE / 2:
        s = put(s, aim=aim_at(s, blocks) + random.uniform(-0.3, 0.3) * get(s, "tick"))
    target = get(s, "ball_x") + 0.5 - get(s, "aim") - SLATE / 2
    slate = get(s, "slate")
    move = max(-SLATE_SPEED, min(SLATE_SPEED, target - slate))
    return put(s, slate=max(0.0, min(SIDE - SLATE, slate + move)))


def _slide(s: Unit, to: float) -> Unit:
    return put(s, slate=max(0.0, min(SIDE - SLATE, to)))


def player(s: Unit, left: bool, right: bool, exact: bool = False) -> Unit:
    """Arrow keys: the first frame moves the slate one cell, and each frame the key stays down
    moves it RAMP times further, up to SLATE_SPEED. A terminal repeats a held key only now and
    then, so there a press keeps the slate going for HOLD frames; with `exact` keys (reported
    every frame they are held) it stops the frame the key comes up."""
    if left != right:
        same = get(s, "hold") and bool(get(s, "leftward")) == left
        s = put(s, hold=2 if exact else HOLD, leftward=left, follow=False,
                ramp=min(24, get(s, "ramp") + 1) if same else 0)
    elif exact:
        s = put(s, hold=0)
    hold = get(s, "hold")
    if not hold:
        return put(s, ramp=0) if get(s, "ramp") else s
    step = min(SLATE_SPEED, CELL * RAMP ** get(s, "ramp"))
    if not exact and get(s, "hold") < HOLD:             # coasting on a terminal key press
        s = put(s, ramp=min(24, get(s, "ramp") + 1))
    return put(_slide(s, get(s, "slate") + (-step if get(s, "leftward") else step)), hold=hold - 1)


def pointer(s: Unit, keys: set) -> Unit:
    """The mouse: ("pointer", x) in keys aims the slate's centre at game-unit x, to the cell, and
    the slate follows it at up to POINTER_SPEED; ("nudge", n) moves the slate n cells."""
    for key in keys:
        if isinstance(key, tuple) and key[0] == "pointer":
            s = put(s, pointer=max(0.0, min(SIDE - CELL, key[1])), follow=True, hold=0, ramp=0)
        elif isinstance(key, tuple) and key[0] == "nudge":
            s = put(_slide(s, get(s, "slate") + key[1] * CELL), follow=False, hold=0, ramp=0)
    if get(s, "follow"):
        slate = get(s, "slate")
        move = get(s, "pointer") - SLATE / 2 - slate
        s = _slide(s, slate + max(-POINTER_SPEED, min(POINTER_SPEED, move)))
    return s


def finish(s: Unit, records: Unit) -> tuple:
    """At the end of a game: update and save the records Unit."""
    score, level = get(s, "score"), get(s, "level") + 1
    if score <= RECORDS.get(records, "breaker_score"):
        return s, records
    records = RECORDS.set(records, breaker_score=score,
                          breaker_level=max(level, RECORDS.get(records, "breaker_level")))
    save_records(records)
    return put(s, new_best=True), records


def tick(game: tuple, keys: set):
    s, blocks, sparks, records = game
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
        return (*physics(computer(s, blocks), blocks, sparks), records)
    if screen in (OVER, WON):
        if pressed(keys, " ", 10, 13):
            return new_game(records, get(s, "auto"), get(s, "show"))
        return s, blocks, sparks, records
    if pressed(keys, "p"):
        return put(s, screen=PLAYING if screen == PAUSED else PAUSED), blocks, sparks, records
    if screen == PAUSED:
        return s, blocks, sparks, records
    if get(s, "auto"):
        s = computer(s, blocks)
    else:
        left, right = pressed(keys, 260, "a"), pressed(keys, 261, "d")    # KEY_LEFT, KEY_RIGHT
        s = pointer(player(s, left, right, EXACT in keys), keys)
        if get(s, "stuck") and pressed(keys, " ", 259):                   # space or KEY_UP
            s = launch(s, right - left)
    s, blocks, sparks = physics(s, blocks, sparks)
    if get(s, "screen") in (OVER, WON) and not get(s, "auto"):
        s, records = finish(s, records)
    return s, blocks, sparks, records


def sounds(before: tuple, after: tuple) -> list:
    """The sounds one frame calls for (see unitsound.py): bricks, the slate, walls, lives, levels."""
    a, b = before[0], after[0]
    if get(a, "screen") != PLAYING or get(b, "screen") not in (PLAYING, OVER, WON):
        return []
    out = []
    if get(b, "screen") == WON:
        return ["win"]
    if get(b, "level") > get(a, "level"):
        return ["level"]
    hp = list(zip(before[1].values(), after[1].values()))
    if any(old and not new for old, new in hp):
        out.append("break")
    elif any(new < old for old, new in hp):
        out.append("brick")
    if get(b, "hits") > get(a, "hits"):
        out.append("paddle")
    if get(a, "stuck") and not get(b, "stuck"):
        out.append("launch")
    if not out and not get(b, "stuck") and not get(a, "stuck") and (
            (get(a, "vx") > 0) != (get(b, "vx") > 0) or (get(a, "vy") > 0) != (get(b, "vy") > 0)):
        out.append("wall")
    if get(b, "lives") < get(a, "lives"):
        out.append("lose" if get(b, "screen") == OVER else "life")
    return out



# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

def _templates() -> dict:
    """Each kind of block as a branch template: 625 x 125 cells with a gap on the right and
    below, a lighter top edge, and crumbling stages that keep fewer and fewer cells."""
    high, wide = SCALE, 5 * SCALE
    rows, cols = np.arange(high)[:, None], np.arange(wide)[None, :]
    body = (cols < wide - 18) & (rows < high - 14)
    edge = body & (rows < 16)
    noise = np.random.default_rng(5).random((high, wide))
    out = {}
    for char, top in (*zip("12345", "ABCDE"), ("*", "*")):
        image = np.full((high, wide), ord(" "), np.uint8)
        image[body], image[edge] = ord(char), ord(top)
        out[char] = branch_template(3, image)
    for char, keep in (("a", 0.6), ("b", 0.32), ("c", 0.12)):
        image = np.full((high, wide), ord(" "), np.uint8)
        image[body & (noise < keep)] = ord(char)
        out[char] = branch_template(3, image)
    return out


TEMPLATES = _templates()


def draw_field(s: Unit, blocks: Unit, sparks: Unit) -> Unit:
    """One frame: a depth-10 Unit of 3125 x 3125 cells."""
    canvas = Canvas()
    for i, (hp, spark) in enumerate(zip(blocks.values(), sparks.values())):
        path = (i // 25, i // 5 % 5, i % 5)             # the blocks Unit's path is the field's prefix
        if hp:                                          # a block is one branch: one slice of cells
            canvas.branch(path, TEMPLATES["*" if spark >= 4 else str(hp)])
        elif spark:                                     # a broken block crumbles away
            canvas.branch(path, TEMPLATES["abc"[min(2, (5 - spark) // 2)]])
    if not get(s, "stuck"):
        canvas.disc(get(s, "trail2_x") + 0.5, get(s, "trail2_y") + 0.5, 0.2, "t")
        canvas.disc(get(s, "trail_x") + 0.5, get(s, "trail_y") + 0.5, 0.3, "u")
    slate = get(s, "slate")
    canvas.rect(slate, SLATE_Y + 0.05, slate + SLATE, SLATE_Y + 0.45, "P")
    canvas.disc(get(s, "ball_x") + 0.5, get(s, "ball_y") + 0.5, 0.45, "o")
    return canvas.unit()


HP_COLOURS = {"1": "cyan", "2": "green", "3": "yellow", "4": "magenta", "5": "red"}
STYLE = {"o": ("██", "white", True), "u": ("▐▌", "yellow", False), "t": ("▐▌", "yellow", False),
         "P": ("▀▀", "green", True),
         "a": ("▓▓", "yellow", True), "b": ("▒▒", "yellow", False), "c": ("░░", "red", False)}
TERMINAL = {"priority": " cbaABCDE12345*Ptuo", "minimum": {"P": 0.2}, "points": "otu"}  # see field_rows
PIXELS = {"o": ("white", True, False), "u": ("yellow", False, False), "t": ("yellow", False, True),
          "P": ("green", True, False), "*": ("white", True, False),
          "a": ("yellow", True, False), "b": ("yellow", False, False), "c": ("red", False, True),
          **{d: (c, False, False) for d, c in HP_COLOURS.items()},
          **{e: (c, True, False) for e, c in zip("ABCDE", HP_COLOURS.values())}}


def style(ch: str, x: int, y: int):
    if ch in "ABCDE":
        ch = "12345"["ABCDE".index(ch)]
    if ch in HP_COLOURS:
        return ("▆▆" if x % 5 < 4 else "▆ "), HP_COLOURS[ch], ch == "5"
    if ch == "*":                                       # just hit
        return ("▆▆" if x % 5 < 4 else "▆ "), "white", True
    if ch in "abc" and x % 5 == 4:
        text, colour, bold = STYLE[ch]
        return text[0] + " ", colour, bold
    return STYLE.get(ch, (ch * 2, None, False))


def blocks_lines(blocks: Unit) -> list:
    lines = ["blocks Unit · 125 cells", " row  hit points, · = gone"]
    for y in range(FIRST_ROW, FIRST_ROW + len(LEVELS[0])):
        values = [blocks.value(block_path(5 * c, y)) for c in range(5)]
        lines.append(f"  {y:02d}  " + " ".join(str(v) if v else "·" for v in values))
    return lines


def draw(scr, game: tuple):
    s, blocks, sparks, records = game
    alert = get(s, "alert")
    border = "blue"
    if alert and alert // 4 % 2 == 0:
        border = "red" if get(s, "alert_kind") == LOST else "green"
    scr.field(draw_field(s, blocks, sparks), style, floor=False, border=border, colours=PIXELS, terminal=TERMINAL)
    screen, level, lives = get(s, "screen"), get(s, "level"), get(s, "lives")
    x = PANEL
    scr.put(0, x, "U N I T   B R E A K E R", "yellow", True)
    scr.big(2, x, f"{min(get(s, 'score'), 9999):04d}", "green")
    scr.put(8, x, f"level {level + 1} of {len(LEVELS)}")
    scr.put(9, x, "lives " + "■" * lives + "□" * (MAX_LIVES - lives), "red")
    scr.put(10, x, f"blocks left {blocks_left(blocks)}")
    speed = speed_for(s)
    bar = 1 + round((speed - MIN_SPEED) / (MAX_SPEED - MIN_SPEED) * 15)
    scr.put(11, x, "speed " + "█" * bar + "░" * (16 - bar), "red" if bar > 11 else "yellow")
    scr.put(12, x, f"record {RECORDS.get(records, 'breaker_score')}", "green")
    combo = get(s, "combo")
    if combo > 1 and not get(s, "stuck"):
        scr.put(10, x + 17, f"combo ×{combo}", "magenta", True)
    scr.put(14, x, "←/→ A/D or mouse: slate", "blue")
    scr.put(15, x, "space or click: launch", "blue")
    scr.put(16, x, "P pause  U units  Q menu", "blue")
    show = get(s, "show")
    if show == 1:
        lines = unit_lines(s, STATE.size, f"state Unit · {STATE.size} cells")
    elif show == 2:
        lines = blocks_lines(blocks)
    else:
        lines = []
    for i, line in enumerate(lines[:SIDE - 16]):
        scr.put(18 + i, x, line, "cyan" if i == 0 else None)

    record = RECORDS.get(records, "breaker_score")
    new_best = ["", "NEW RECORD!"] if get(s, "new_best") else []
    if screen == TITLE:
        best = f"record {record} · level {RECORDS.get(records, 'breaker_level')}" if record else "no record yet"
        scr.dialog(11, "U N I T   B R E A K E R", ["space play", "C     watch the computer", "Q     quit", "",
                                                  best])
    elif screen == PAUSED:
        scr.dialog(12, "PAUSED", ["P     continue", "Q     menu"])
    elif screen == OVER:
        scr.dialog(11, "GAME OVER", [f"score {get(s, 'score')} · level {level + 1}", *new_best, "",
                                     "space play again", "Q     menu"], "red")
    elif screen == WON:
        scr.dialog(11, "ALL FIVE LEVELS CLEARED!", [f"score {get(s, 'score')}",
                                                    f"incl. {WIN_BONUS} per life left", *new_best, "",
                                                    "space play again", "Q     menu"], "green")
    elif get(s, "stuck") and get(s, "flash"):
        cleared = get(s, "alert_kind") == CLEARED and get(s, "alert")
        scr.dialog(13, f"LEVEL {level + 1}", [f"cleared! +{LEVEL_BONUS} per life" if cleared else "",
                                              "" if get(s, "auto") else "space launch"])



# ---------------------------------------------------------------------------
# The unipixel screen: the same game drawn straight onto the grid in full colour
# ---------------------------------------------------------------------------

HP_RGB = {1: (64, 196, 232), 2: (84, 210, 112), 3: (250, 200, 64), 4: (206, 96, 222), 5: (236, 72, 72)}


def _lighter(rgb, k: float) -> tuple:
    return tuple(min(255.0, c + (255 - c) * k) for c in rgb)


def _darker(rgb, k: float) -> tuple:
    return tuple(c * (1 - k) for c in rgb)


def _brick(pen, x: float, y: float, rgb):
    """A block: bevelled, lit from above, with a glint at its corner."""
    pen.rect(x + 0.1, y + 0.1, x + 4.9, y + 0.9, rgb)
    pen.rect(x + 0.1, y + 0.1, x + 4.9, y + 0.3, _lighter(rgb, 0.5))
    pen.rect(x + 0.1, y + 0.7, x + 4.9, y + 0.9, _darker(rgb, 0.45))
    pen.rect(x + 4.7, y + 0.1, x + 4.9, y + 0.9, _darker(rgb, 0.3))
    pen.rect(x + 0.35, y + 0.3, x + 0.75, y + 0.42, (255, 255, 255))


def pixels(fr, game: tuple):
    """The game on the unipixel grid: the field as a square, the panel beside it."""
    s, blocks, sparks, records = game
    x0, y0, side = fr.square()
    u = side / SIDE
    pen = fr.plane(x0, y0, u, clip=(x0, y0, x0 + side, y0 + side))
    pen.gradient(0, 0, SIDE, SIDE, (30, 36, 84), (14, 18, 46))
    for k in range(1, 5):                                     # the field Unit's 5 x 5 branches, faintly
        pen.rect(5 * k - 0.5 / u, 0, 5 * k + 0.5 / u, SIDE, (60, 72, 120), 0.35)
        pen.rect(0, 5 * k - 0.5 / u, SIDE, 5 * k + 0.5 / u, (60, 72, 120), 0.35)

    layer = fr.layer()
    bricks = pen.on(layer)
    for i, (hp, spark) in enumerate(zip(blocks.values(), sparks.values())):
        x, y = (i // 5 % 5) * 5, (i // 25) * 5 + i % 5
        if hp:
            _brick(bricks, x, y, (255, 255, 255) if spark >= 4 else HP_RGB[hp])
        elif spark:                                           # a broken block crumbles and falls
            fall = (5 - spark) * 0.25
            for k in range(7):
                fx = x + 0.3 + (k * 0.71 % 1) * 4.4
                fy = y + 0.2 + (k * 0.37 % 1) * 0.6 + fall * (1 + k % 3)
                size = 0.15 + 0.06 * spark
                bricks.rect(fx, fy, fx + size * 2, fy + size, (250, 210, 120))
    fr.stamp(layer)

    if not get(s, "stuck"):                                   # the ball's trail
        pen.disc(get(s, "trail2_x") + 0.5, get(s, "trail2_y") + 0.5, 0.28, YELLOW, 0.3)
        pen.disc(get(s, "trail_x") + 0.5, get(s, "trail_y") + 0.5, 0.36, YELLOW, 0.55)
    bx, by = get(s, "ball_x") + 0.5, get(s, "ball_y") + 0.5
    pen.disc(bx, by, 1.0, (255, 240, 200), 0.2)               # its glow
    layer = fr.layer()
    sprite = pen.on(layer)
    sprite.disc(bx, by, RADIUS, (250, 250, 255))
    sprite.disc(bx - 0.14, by - 0.14, 0.15, (255, 255, 255))
    sprite.disc(bx + 0.12, by + 0.14, 0.14, (190, 196, 220))
    slate = get(s, "slate")
    top, bottom = SLATE_Y + 0.05, SLATE_Y + 0.55
    sprite.rect(slate + 0.25, top, slate + SLATE - 0.25, bottom, (70, 190, 110))
    sprite.disc(slate + 0.25, (top + bottom) / 2, 0.25, (70, 190, 110))
    sprite.disc(slate + SLATE - 0.25, (top + bottom) / 2, 0.25, (70, 190, 110))
    sprite.rect(slate + 0.25, top, slate + SLATE - 0.25, top + 0.15, (170, 240, 190))
    sprite.rect(slate + 0.25, bottom - 0.12, slate + SLATE - 0.25, bottom, (30, 110, 60))
    fr.stamp(layer)
    for k in range(0, int(side), 6):                         # the open floor: a dashed red line
        fr.rect(x0 + k, y0 + side, x0 + k + 3, y0 + side + 1, RED)

    alert = get(s, "alert")
    border = BLUE
    if alert and alert // 4 % 2 == 0:
        border = RED if get(s, "alert_kind") == LOST else GREEN
    fr.frame(x0 - 1, y0 - 1, x0 + side + 1, y0 + side, border)
    _panel(fr, x0 + side + max(4, x0 + 2), s, blocks, records)
    _dialogs(fr, x0, x0 + side, y0 + side // 3, s, records)


def _panel(fr, x, s, blocks, records):
    width = fr.cols - x - 2
    level, lives, score = get(s, "level"), get(s, "lives"), get(s, "score")
    fr.text(x, 3, "UNIT BREAKER", YELLOW, shadow=SHADOW)
    size = 3 if fr.text_width("0000", 3) <= width else 2
    fr.text(x, 13, f"{min(score, 9999):04d}", GREEN, size, shadow=(0, 30, 10))
    y = 14 + 5 * size + 5
    fr.text(x, y, f"LEVEL {level + 1} OF {len(LEVELS)}", TEXT)
    for k in range(MAX_LIVES):                                # lives: little balls
        fr.disc(x + 3 + k * 8, y + 11, 2.6, RED if k < lives else (60, 40, 50))
    y = fr.lines(x, y + 18, [(f"BLOCKS LEFT {blocks_left(blocks)}", TEXT)], width)
    share = (speed_for(s) - MIN_SPEED) / (MAX_SPEED - MIN_SPEED)
    fr.text(x, y, "SPEED", DIM_TEXT)
    fr.rect(x + 24, y + 1, x + width, y + 4, (40, 46, 64))
    fr.rect(x + 24, y + 1, x + 24 + max(2, (width - 24) * share), y + 4, RED if share > 0.7 else YELLOW)
    combo = get(s, "combo")
    items = [(f"RECORD {RECORDS.get(records, 'breaker_score')}", GREEN),
             (f"COMBO X{combo}", MAGENTA) if combo > 1 and not get(s, "stuck") else None, None,
             ("A D / MOUSE  MOVE", BLUE), ("SPACE  LAUNCH", BLUE), ("P PAUSE", BLUE), ("U UNITS", BLUE),
             ("Q MENU", BLUE)]
    y = fr.lines(x, y + 9, items, width)
    show = get(s, "show")
    lines = (unit_lines(s, STATE.size, f"state Unit · {STATE.size} cells") if show == 1
             else blocks_lines(blocks) if show == 2 else [])
    fr.lines(x, y + 3, [(line, CYAN if i == 0 else TEXT) for i, line in enumerate(lines)], width)


def _dialogs(fr, x0, x1, y, s, records):
    screen, level = get(s, "screen"), get(s, "level")
    record = RECORDS.get(records, "breaker_score")
    best = ["", "NEW RECORD!"] if get(s, "new_best") else []
    if screen == TITLE:
        fr.dialog(x0, x1, y, "UNIT BREAKER", ["SPACE  PLAY", "C  WATCH THE COMPUTER", "Q  QUIT", "",
                                              f"RECORD {record} · LEVEL {RECORDS.get(records, 'breaker_level')}"
                                              if record else "NO RECORD YET"])
    elif screen == PAUSED:
        fr.dialog(x0, x1, y, "PAUSED", ["P  CONTINUE", "Q  MENU"])
    elif screen == OVER:
        fr.dialog(x0, x1, y, "GAME OVER", [f"SCORE {get(s, 'score')} · LEVEL {level + 1}", *best, "",
                                           "SPACE  PLAY AGAIN", "Q  MENU"], RED)
    elif screen == WON:
        fr.dialog(x0, x1, y, "ALL CLEARED!", [f"SCORE {get(s, 'score')}", f"INCL. {WIN_BONUS} PER LIFE LEFT",
                                              *best, "", "SPACE  PLAY AGAIN", "Q  MENU"], GREEN)
    elif get(s, "stuck") and get(s, "flash"):
        cleared = get(s, "alert_kind") == CLEARED and get(s, "alert")
        fr.dialog(x0, x1, y, f"LEVEL {level + 1}", [f"CLEARED! +{LEVEL_BONUS} PER LIFE" if cleared else "",
                                                    "" if get(s, "auto") else "SPACE  LAUNCH"])

# ---------------------------------------------------------------------------

def demo(frames: int, every: int) -> tuple:
    """The computer plays without curses, printing every `every`th frame."""
    s, blocks, sparks, _ = new_game(None, auto=True)
    for frame in range(frames):
        s, blocks, sparks = physics(computer(s, blocks), blocks, sparks)
        if frame % every == 0:
            rows = field_rows(draw_field(s, blocks, sparks), **TERMINAL)
            print("\n".join("".join(c * 2 for c in row) for row in rows))
            print(f"frame {frame}  level {get(s, 'level') + 1}  lives {get(s, 'lives')}  "
                  f"score {get(s, 'score')}  blocks {blocks_left(blocks)}\n")
        if get(s, "screen") != PLAYING:
            break
    outcome = {OVER: "game over", WON: "all levels cleared"}.get(get(s, "screen"), "stopped")
    print(f"{outcome} after {frame + 1} frames: level {get(s, 'level') + 1}, score {get(s, 'score')}, "
          f"lives {get(s, 'lives')}")
    return s, blocks


def cli():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--demo", type=int, nargs="?", const=30000, metavar="FRAMES",
                   help="the computer plays, printed")
    p.add_argument("--every", type=int, default=3000, help="with --demo: print every Nth frame")
    p.add_argument("--fps", type=float, default=FPS)
    args = p.parse_args()
    if args.demo:
        demo(args.demo, args.every)
    else:
        run(new_game(load_records(), True, screen=TITLE), tick, draw, args.fps)


if __name__ == "__main__":
    cli()
