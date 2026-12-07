"""Unit Rally: a two-paddle ball game in which everything is a Unit.

* The **field** is a depth-10 Unit of 3125 x 3125 cells (see unitgame.py), drawn anew every
  frame; the game measures it in 25 x 25 game units of 125 x 125 cells, and a terminal shows
  one character per game unit.
* The **game state** is one Unit of typed cells: positions are five base-5 digit cells (a
  cell coordinate, half of a field path), velocities are unorm cells, the score is an int cell. An int cell holds at
  most 5, so the first to 5 wins.
* A paddle is five game units tall; where the ball meets it sets the angle,
  and every return makes the ball faster.
* The big score digits are Units of boolean cells; the records (best rally, wins against the
  computer) are a Unit saved as a .unit file between games.

    python examples/unit_rally.py            # menu: one player (vs computer) or two players
    python examples/unit_rally.py --demo     # computer against computer, printed frames

Keys: W/S (and ↑/↓ in one-player games) move the left paddle, ↑/↓ the right paddle in
two-player games; P pauses, U shows the state Unit, Q goes back to the menu / quits.
"""
from __future__ import annotations

import argparse
import math
import random

from unitgame import (
    PANEL,
    RECORDS,
    SIDE,
    Canvas,
    Layout,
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
PADDLE = 5                          # one leaf list
LEFT_X, RIGHT_X = 1, SIDE - 2
WIN = 5                             # the largest value an int cell holds
BASE_SPEED, SPEED_UP, MAX_SPEED = 0.45, 0.03, 0.95   # cells per tick
MAX_ANGLE = 0.95                    # radians from horizontal, at the paddle's very edge
PLAYER_SPEED, HOLD = 0.75, 5        # paddle cells per tick; ticks a key press keeps it moving
TITLE, PLAYING, PAUSED, OVER = range(4)
TOP = SIDE - 1                      # the ball's corner stays in 0..24: the ball is 1 x 1

STATE = Layout(
    screen="int", players="int", difficulty="int", show="bool",
    ball_x="pos", ball_y="pos", vx=("signed", 1.0), vy=("signed", 1.0),
    trail_x="pos", trail_y="pos", trail2_x="pos", trail2_y="pos",
    left="pos", right="pos",
    left_hold="int", left_up="bool", right_hold="int", right_up="bool",
    left_score="int", right_score="int",
    rally=("count", 2), best=("count", 2),
    wait=("count", 3),              # ticks until the ball moves
    aim=("signed", 5.0),            # the computer's aiming error this rally
    flash=("count", 2), right_scored="bool",
    new_best="bool",
)
get, put = STATE.get, STATE.set


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------

def new_match(players: int, difficulty: int, show: bool = False, screen: int = PLAYING) -> Unit:
    s = STATE.new(screen=screen, players=players, difficulty=difficulty, show=show,
                  left=(SIDE - PADDLE) / 2, right=(SIDE - PADDLE) / 2)
    return serve(s, rightward=random.random() < 0.5)


def serve(s: Unit, rightward: bool) -> Unit:
    angle = random.uniform(-0.5, 0.5)
    x, y = SIDE / 2, random.uniform(5, SIDE - 5)
    return put(s, ball_x=x, ball_y=y, trail_x=x, trail_y=y, trail2_x=x, trail2_y=y,
               vx=BASE_SPEED * math.cos(angle) * (1 if rightward else -1),
               vy=BASE_SPEED * math.sin(angle), rally=0, wait=FPS, aim=0.0)


def predict(s: Unit) -> float:
    """Where the ball will cross the paddle it is heading for, walls included."""
    x, y, vx, vy = (get(s, k) for k in ("ball_x", "ball_y", "vx", "vy"))
    face = LEFT_X + 1 if vx < 0 else RIGHT_X - 1
    t = (face - x) / vx if vx else 0
    y = (y + vy * max(0.0, t)) % (2 * TOP)
    return 2 * TOP - y if y > TOP else y


def computer(s: Unit, side: str) -> Unit:
    d = get(s, "difficulty")
    top = get(s, side)
    paddle_x = LEFT_X if side == "left" else RIGHT_X
    vx = get(s, "vx")
    toward = vx < 0 if side == "left" else vx > 0
    near = abs(get(s, "ball_x") - paddle_x) < 6 + 4 * d       # weaker computers react later
    target = predict(s) + 0.5 + get(s, "aim") if toward and near and not get(s, "wait") else SIDE / 2
    speed = 0.2 + 0.09 * d
    move = max(-speed, min(speed, target - (top + PADDLE / 2)))
    return put(s, **{side: max(0.0, min(SIDE - PADDLE, top + move))})


def player(s: Unit, side: str, up: bool, down: bool) -> Unit:
    """Key presses start a short glide, so a held key moves the paddle smoothly."""
    if up or down:
        s = put(s, **{f"{side}_hold": HOLD, f"{side}_up": up})
    hold = get(s, f"{side}_hold")
    if not hold:
        return s
    step = -PLAYER_SPEED if get(s, f"{side}_up") else PLAYER_SPEED
    top = max(0.0, min(SIDE - PADDLE, get(s, side) + step))
    return put(s, **{side: top, f"{side}_hold": hold - 1})


def physics(s: Unit) -> Unit:
    flash = get(s, "flash")
    if flash:
        s = put(s, flash=flash - 1)
    wait = get(s, "wait")
    if wait:
        return put(s, wait=wait - 1)
    x, y, vx, vy = (get(s, k) for k in ("ball_x", "ball_y", "vx", "vy"))
    s = put(s, trail2_x=get(s, "trail_x"), trail2_y=get(s, "trail_y"), trail_x=x, trail_y=y)
    nx, ny = x + vx, y + vy                         # (x, y): the ball's 1 x 1 square's corner
    if ny < 0:
        ny, vy = -ny, -vy
    elif ny >= TOP:
        ny, vy = 2 * TOP - ny - 1e-3, -vy
    for side, paddle_x, leftward in (("left", LEFT_X, True), ("right", RIGHT_X, False)):
        face = paddle_x + 1 if leftward else paddle_x - 1
        crossed = (vx < 0 and x >= face > nx) if leftward else (vx > 0 and x <= face <= nx)   # stored to the cell
        top = get(s, side)
        centre = ny + 0.5
        if crossed and top - 0.5 <= centre <= top + PADDLE + 0.5:
            offset = max(-1.0, min(1.0, (centre - (top + PADDLE / 2)) / (PADDLE / 2)))
            rally = get(s, "rally") + 1
            speed = min(MAX_SPEED, BASE_SPEED + SPEED_UP * rally)
            angle = offset * MAX_ANGLE
            vx = speed * math.cos(angle) * (1 if leftward else -1)
            vy = speed * math.sin(angle)
            nx = face + (0.01 if leftward else -0.01)
            miss = 1.9 + (5 - get(s, "difficulty")) * 0.6   # aiming error: even level 5 can be beaten
            s = put(s, rally=rally, best=max(rally, get(s, "best")), aim=random.gauss(0, miss))
    if nx < 0 or nx >= TOP:
        right_scored = nx < 0
        name = "right_score" if right_scored else "left_score"
        s = put(s, **{name: get(s, name) + 1}, flash=FPS, right_scored=right_scored)
        if get(s, name) >= WIN:
            return put(s, screen=OVER) if get(s, "screen") == PLAYING else \
                new_match(0, get(s, "difficulty"), get(s, "show"), TITLE)
        return serve(s, rightward=not right_scored)
    return put(s, ball_x=nx, ball_y=ny, vx=vx, vy=vy)


def finish(s: Unit, records: Unit) -> tuple:
    """At the end of a match: update and save the records Unit."""
    best = RECORDS.get(records, "rally_best")
    updates = {}
    if get(s, "best") > best:
        updates["rally_best"] = get(s, "best")
    if get(s, "players") == 1 and get(s, "left_score") > get(s, "right_score"):
        updates["rally_wins"] = RECORDS.get(records, "rally_wins") + 1
        updates["rally_beaten"] = max(RECORDS.get(records, "rally_beaten"), get(s, "difficulty"))
    if updates:
        records = RECORDS.set(records, **updates)
        save_records(records)
    return put(s, new_best="rally_best" in updates), records


def tick(game: tuple, keys: set):
    s, records = game
    screen = get(s, "screen")
    if pressed(keys, "q", 27):
        return None if screen == TITLE else (new_match(0, get(s, "difficulty"), get(s, "show"), TITLE), records)
    if pressed(keys, "u"):
        s = put(s, show=not get(s, "show"))
    if screen == TITLE:
        d = get(s, "difficulty")
        if pressed(keys, 260, "-", "a"):            # ← KEY_LEFT
            s = put(s, difficulty=max(1, d - 1))
        if pressed(keys, 261, "+", "=", "d"):        # → KEY_RIGHT
            s = put(s, difficulty=min(5, d + 1))
        for players in (1, 2):
            if pressed(keys, str(players)):
                return new_match(players, get(s, "difficulty"), get(s, "show")), records
        if pressed(keys, " ", 10, 13):                 # space / Enter (or a pad's A): one player
            return new_match(1, get(s, "difficulty"), get(s, "show")), records
        return physics(computer(computer(s, "left"), "right")), records
    if screen == OVER:
        if pressed(keys, " ", 10, 13):
            return new_match(get(s, "players"), get(s, "difficulty"), get(s, "show")), records
        return s, records
    if pressed(keys, "p"):
        return put(s, screen=PLAYING if screen == PAUSED else PAUSED), records
    if screen == PAUSED:
        return s, records
    two = get(s, "players") == 2
    up_arrow, down_arrow = 259 in keys, 258 in keys     # KEY_UP, KEY_DOWN
    s = player(s, "left", pressed(keys, "w") or (not two and up_arrow),
               pressed(keys, "s") or (not two and down_arrow))
    s = player(s, "right", up_arrow, down_arrow) if two else computer(s, "right")
    s = physics(s)
    if get(s, "screen") == OVER:
        s, records = finish(s, records)
    return s, records


def sounds(before: tuple, after: tuple) -> list:
    """The sounds one frame calls for (see unitsound.py): returns, walls, points, the end."""
    a, b = before[0], after[0]
    if get(a, "screen") != PLAYING or get(b, "screen") not in (PLAYING, OVER):
        return []
    out = []
    if get(b, "rally") > get(a, "rally"):
        out.append("paddle")
    scored = (get(b, "left_score"), get(b, "right_score")) != (get(a, "left_score"), get(a, "right_score"))
    if not out and not scored and (get(a, "vy") > 0) != (get(b, "vy") > 0):
        out.append("wall")
    one = get(b, "players") == 1
    if get(b, "left_score") > get(a, "left_score"):
        out.append("point")
    if get(b, "right_score") > get(a, "right_score"):
        out.append("miss" if one else "point")
    if get(b, "screen") == OVER:
        out.append("lose" if one and get(b, "right_score") > get(b, "left_score") else "win")
    return out



# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

_NET = None


def background():
    """The empty field with its net, drawn once."""
    global _NET
    if _NET is None:
        canvas = Canvas()
        for y in range(0, SIDE, 2):
            canvas.rect(SIDE / 2 - 0.06, y + 0.15, SIDE / 2 + 0.06, y + 0.85, ":")
        _NET = canvas.cells
    return _NET


def draw_field(s: Unit) -> Unit:
    """One frame: a depth-10 Unit of 3125 x 3125 cells."""
    canvas = Canvas(background())
    if not get(s, "wait"):
        canvas.disc(get(s, "trail2_x") + 0.5, get(s, "trail2_y") + 0.5, 0.2, "t")
        canvas.disc(get(s, "trail_x") + 0.5, get(s, "trail_y") + 0.5, 0.3, "u")
    for side, x, char in (("left", LEFT_X, "L"), ("right", RIGHT_X, "R")):
        top = get(s, side)
        canvas.rect(x + 0.2, top, x + 0.8, top + PADDLE, char)
    if get(s, "wait") // 4 % 2 == 0:                # the ball blinks before a serve
        canvas.disc(get(s, "ball_x") + 0.5, get(s, "ball_y") + 0.5, 0.45, "o")
    return canvas.unit()


STYLE = {"o": ("██", "yellow", True), "u": ("▐▌", "yellow", False), "t": ("▐▌", "red", False),
         "L": ("██", "cyan", True), "R": ("██", "magenta", True), ":": ("▕▏", "blue", False)}
TERMINAL = {"priority": " :tuLRo", "minimum": {"L": 0.3, "R": 0.3}, "points": "otu"}  # see field_rows
PIXELS = {"o": ("yellow", True, False), "u": ("yellow", False, True), "t": ("red", False, True),
          "L": ("cyan", True, False), "R": ("magenta", True, False), ":": ("blue", False, False)}


def draw(scr, game: tuple):
    s, records = game
    flash = get(s, "flash")
    border = "blue"
    if flash and flash // 4 % 2 == 0:               # the scorer's colour flashes round the field
        border = "magenta" if get(s, "right_scored") else "cyan"
    scr.field(draw_field(s), lambda ch, x, y: STYLE.get(ch, (ch * 2, None, False)), border=border,
              colours=PIXELS, terminal=TERMINAL)
    screen, players, d = get(s, "screen"), get(s, "players"), get(s, "difficulty")
    left, right = get(s, "left_score"), get(s, "right_score")
    dots = "●" * d + "○" * (5 - d)

    x = PANEL
    scr.put(0, x, "U N I T   R A L L Y", "yellow", True)
    scr.big(2, x, str(left), "cyan")
    scr.big(2, x + 7, ":", None)
    scr.big(2, x + 13, str(right), "magenta")
    names = {0: ("computer", "computer"), 1: ("you", "computer"), 2: ("W/S", "↑/↓")}[players]
    scr.put(8, x, f"{names[0]:<9} vs {names[1]}")
    scr.put(9, x, f"first to {WIN}   computer {dots}")
    rally = get(s, "rally")
    scr.put(11, x, f"rally {rally:<3} best {get(s, 'best'):<3} ever {RECORDS.get(records, 'rally_best')}")
    speed = min(MAX_SPEED, BASE_SPEED + SPEED_UP * rally)
    bar = round((speed - BASE_SPEED) / (MAX_SPEED - BASE_SPEED) * 16)
    scr.put(12, x, "speed " + "▮" * bar + "▯" * (16 - bar), "red" if bar > 11 else "yellow")
    if flash and flash // 5 % 2 == 0 and screen == PLAYING:
        scr.put(14, x, "◀ POINT" if not get(s, "right_scored") else "POINT ▶", "green", True)
    scr.put(16, x, "P pause  U units  Q menu", "blue")
    if get(s, "show"):
        lines = ["field Unit · depth 10 · 3125²"] + unit_lines(s, STATE.size, f"state Unit · {STATE.size} cells")
        for i, line in enumerate(lines[:SIDE - 16]):
            scr.put(18 + i, x, line, "cyan" if i == 0 else None)

    if screen == TITLE:
        wins, beaten = RECORDS.get(records, "rally_wins"), RECORDS.get(records, "rally_beaten")
        record = f"wins {wins} · beaten {'●' * beaten + '○' * (5 - beaten)}" if wins else "computer not beaten yet"
        scr.dialog(6, "U N I T   R A L L Y", ["1     one player (or space)", "2     two players", "",
                                              f"← →   computer {dots}", "Q     quit", "",
                                              record])
    elif screen == PAUSED:
        scr.dialog(10, "PAUSED", ["P     continue", "Q     menu"])
    elif screen == OVER:
        if players == 1:
            text = "YOU WIN!" if left > right else "THE COMPUTER WINS"
        else:
            text = "LEFT WINS" if left > right else "RIGHT WINS"
        best = f"best rally {get(s, 'best')}" + ("  NEW RECORD!" if get(s, "new_best") else "")
        scr.dialog(8, text, [f"{left} : {right}    {best}", "", "space play again", "Q     menu"],
                   "green" if players != 1 or left > right else "red")



# ---------------------------------------------------------------------------
# The unipixel screen: the same match drawn straight onto the grid in full colour
# ---------------------------------------------------------------------------

PADDLE_RGB = {"left": (64, 210, 236), "right": (222, 100, 236)}


def pixels(fr, game: tuple):
    """The match on the unipixel grid: a court lit from above, glowing paddles and ball, the
    score large on the court behind them; the panel beside it."""
    s, records = game
    x0, y0, side = fr.square()
    u = side / SIDE
    pen = fr.plane(x0, y0, u, clip=(x0, y0, x0 + side, y0 + side))
    pen.gradient(0, 0, SIDE, SIDE, (22, 40, 74), (10, 18, 40))
    pen.disc(SIDE / 2, SIDE / 2, 11, (40, 70, 120), 0.25)           # light on the middle of the court
    left, right = get(s, "left_score"), get(s, "right_score")
    size = max(2, int(side / 30))
    for score, cx, rgb in ((left, x0 + side / 4, PADDLE_RGB["left"]), (right, x0 + 3 * side / 4, PADDLE_RGB["right"])):
        fr.text(cx - fr.text_width(str(score), size) / 2, y0 + side * 0.12, str(score), rgb, size, a=0.22)
    for y in range(0, SIDE, 2):                                      # the net
        pen.rect(SIDE / 2 - 0.08, y + 0.2, SIDE / 2 + 0.08, y + 1.0, (150, 170, 220), 0.7)
    pen.rect(0, 0, SIDE, 0.12, (150, 170, 220), 0.6)                 # the side lines
    pen.rect(0, SIDE - 0.12, SIDE, SIDE, (150, 170, 220), 0.6)

    wait = get(s, "wait")
    if not wait:
        pen.disc(get(s, "trail2_x") + 0.5, get(s, "trail2_y") + 0.5, 0.25, (255, 120, 60), 0.35)
        pen.disc(get(s, "trail_x") + 0.5, get(s, "trail_y") + 0.5, 0.35, (255, 200, 80), 0.55)
    layer = fr.layer()
    sprite = pen.on(layer)
    for name, x in (("left", LEFT_X), ("right", RIGHT_X)):
        top, rgb = get(s, name), PADDLE_RGB[name]
        pen.rect(x - 0.3, top - 0.3, x + 1.3, top + PADDLE + 0.3, rgb, 0.18)     # its glow
        sprite.rect(x + 0.2, top + 0.2, x + 0.8, top + PADDLE - 0.2, rgb)
        sprite.disc(x + 0.5, top + 0.25, 0.3, rgb)
        sprite.disc(x + 0.5, top + PADDLE - 0.25, 0.3, rgb)
        sprite.rect(x + 0.3, top + 0.3, x + 0.45, top + PADDLE - 0.3, tuple(min(255, c + 90) for c in rgb))
    bx, by = get(s, "ball_x") + 0.5, get(s, "ball_y") + 0.5
    if wait // 4 % 2 == 0:                                           # the ball blinks before a serve
        pen.disc(bx, by, 1.0, (255, 230, 120), 0.22)
        sprite.disc(bx, by, 0.45, (255, 220, 70))
        sprite.disc(bx - 0.13, by - 0.13, 0.15, (255, 250, 210))
    fr.stamp(layer)

    flash = get(s, "flash")
    border = BLUE
    if flash and flash // 4 % 2 == 0:                                # the scorer's colour flashes
        border = MAGENTA if get(s, "right_scored") else CYAN
    fr.frame(x0 - 1, y0 - 1, x0 + side + 1, y0 + side + 1, border)
    _panel(fr, x0 + side + max(4, x0 + 2), s, records)
    _dialogs(fr, x0, x0 + side, y0 + side // 4, s, records)


def _panel(fr, x, s, records):
    width = fr.cols - x - 2
    screen, players, d = get(s, "screen"), get(s, "players"), get(s, "difficulty")
    left, right = get(s, "left_score"), get(s, "right_score")
    fr.text(x, 3, "UNIT RALLY", YELLOW, shadow=SHADOW)
    size = 3 if fr.text_width("0:0", 3) <= width else 2
    fr.text(x, 13, str(left), CYAN, size, shadow=SHADOW)
    fr.text(x + fr.text_width("0:", size), 13, str(right), MAGENTA, size, shadow=SHADOW)
    fr.text(x + fr.text_width("0", size), 13, ":", TEXT, size)
    names = {0: ("COMPUTER", "COMPUTER"), 1: ("YOU", "COMPUTER"), 2: ("W/S", "UP/DOWN")}[players]
    y = 14 + 5 * size + 5
    rally = get(s, "rally")
    items = [(f"{names[0]} VS {names[1]}", TEXT), (f"FIRST TO {WIN}", DIM_TEXT), None,
             (f"RALLY {rally}  BEST {get(s, 'best')}", TEXT), (f"EVER {RECORDS.get(records, 'rally_best')}", GREEN)]
    y = fr.lines(x, y, items, width)
    fr.text(x, y, "COMPUTER", DIM_TEXT)
    for k in range(5):
        fr.disc(x + 36 + k * 6, y + 2, 2, YELLOW if k < d else (60, 60, 70))
    speed = min(MAX_SPEED, BASE_SPEED + SPEED_UP * rally)
    share = (speed - BASE_SPEED) / (MAX_SPEED - BASE_SPEED)
    fr.text(x, y + 8, "SPEED", DIM_TEXT)
    fr.rect(x + 24, y + 9, x + width, y + 12, (40, 46, 64))
    fr.rect(x + 24, y + 9, x + 24 + max(2, (width - 24) * share), y + 12, RED if share > 0.7 else YELLOW)
    y += 18
    flash = get(s, "flash")
    if flash and flash // 5 % 2 == 0 and screen == PLAYING:
        fr.text(x, y, "< POINT" if not get(s, "right_scored") else "POINT >", GREEN, shadow=SHADOW)
    y = fr.lines(x, y + 10, [("P PAUSE", BLUE), ("U UNITS", BLUE), ("Q MENU", BLUE)], width)
    if get(s, "show"):
        lines = ["field Unit · depth 10 · 3125²"] + unit_lines(s, STATE.size, f"state Unit · {STATE.size} cells")
        fr.lines(x, y + 3, [(line, CYAN if i == 0 else TEXT) for i, line in enumerate(lines)], width)


def _dialogs(fr, x0, x1, y, s, records):
    screen, players, d = get(s, "screen"), get(s, "players"), get(s, "difficulty")
    left, right = get(s, "left_score"), get(s, "right_score")
    if screen == TITLE:
        wins, beaten = RECORDS.get(records, "rally_wins"), RECORDS.get(records, "rally_beaten")
        record = f"WINS {wins} · BEATEN {beaten} OF 5" if wins else "COMPUTER NOT BEATEN YET"
        fr.dialog(x0, x1, y, "UNIT RALLY", ["1  ONE PLAYER (OR SPACE)", "2  TWO PLAYERS", "",
                                            f"< >  COMPUTER {d} OF 5", "Q  QUIT", "", record])
    elif screen == PAUSED:
        fr.dialog(x0, x1, y, "PAUSED", ["P  CONTINUE", "Q  MENU"])
    elif screen == OVER:
        if players == 1:
            text = "YOU WIN!" if left > right else "COMPUTER WINS"
        else:
            text = "LEFT WINS" if left > right else "RIGHT WINS"
        best = f"BEST RALLY {get(s, 'best')}" + ("  NEW RECORD!" if get(s, "new_best") else "")
        fr.dialog(x0, x1, y, text, [f"{left} : {right}", best, "", "SPACE  PLAY AGAIN", "Q  MENU"],
                  GREEN if players != 1 or left > right else RED)

# ---------------------------------------------------------------------------

def demo(frames: int, every: int) -> Unit:
    """Computer against computer without curses, printing every `every`th frame."""
    s = new_match(0, 3)
    for frame in range(frames):
        s = physics(computer(computer(s, "left"), "right"))
        if frame % every == 0:
            print("\n".join("".join(c * 2 for c in row) for row in field_rows(draw_field(s), **TERMINAL)))
            print(f"frame {frame}  {get(s, 'left_score')} : {get(s, 'right_score')}  rally {get(s, 'rally')}")
            print("\n".join(unit_lines(s, STATE.size, "state Unit")) + "\n")
        if get(s, "screen") != PLAYING:
            break
    print(f"final {get(s, 'left_score')} : {get(s, 'right_score')} after {frame + 1} frames, "
          f"best rally {get(s, 'best')}")
    return s


def cli():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--demo", type=int, nargs="?", const=3000, metavar="FRAMES",
                   help="computer against computer, printed")
    p.add_argument("--every", type=int, default=600, help="with --demo: print every Nth frame")
    p.add_argument("--fps", type=float, default=FPS)
    args = p.parse_args()
    if args.demo:
        demo(args.demo, args.every)
    else:
        run((new_match(0, 3, screen=TITLE), load_records()), tick, draw, args.fps)


if __name__ == "__main__":
    cli()
