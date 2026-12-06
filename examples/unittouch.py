"""Touch controls for Unit Arcade on phones and tablets: on-screen buttons over the game, and taps
anywhere else working as clicks.

Every finger is followed on its own (SDL's FINGERDOWN, FINGERMOTION and FINGERUP), so one thumb can
steer while the other holds the throttle. A finger that lands on a button holds it until it lifts
(sliding onto a neighbouring button moves the hold, as on a D-pad); a finger that lands anywhere
else is a tap, and while it moves it is a drag (Unit Breaker's slate follows it). Mouse events that
SDL makes from touches are ignored (`from_touch`), so nothing is pressed twice.

The buttons appear once the screen is touched (or with `shown=True`), so a desktop game with a
mouse and keyboard looks as it did. Each game picks a layout: buttons by name, where they sit (as
fractions of the window) and what they say.
"""
from __future__ import annotations

import math

PAD = 0.1            # a button's radius, as a share of the window's shorter side
BACK_RGB = (20, 24, 40)
EDGE_RGB = (170, 190, 235)
HOLD_RGB = (250, 210, 70)

# Where buttons go, from a corner: (from the right?, from the bottom?, across, down, size), the
# distances in button radii. A D-pad (or a steering pair) bottom left, actions bottom right, small
# buttons along the top right; on any shape of screen the clusters keep apart.
SPOTS = {
    "steer_left": (0, 1, 1.35, 1.35, 1.0), "steer_right": (0, 1, 3.85, 1.35, 1.0),
    "up": (0, 1, 3.0, 4.55, 0.78), "down": (0, 1, 3.0, 1.35, 0.78),
    "left": (0, 1, 1.4, 2.95, 0.78), "right": (0, 1, 4.6, 2.95, 0.78),
    "a": (1, 1, 1.35, 1.35, 1.0), "b": (1, 1, 3.85, 1.15, 1.0), "c": (1, 1, 1.35, 3.85, 1.0),
    "d": (1, 1, 3.85, 3.65, 1.0),
    **{f"top{i + 1}": (1, 0, 0.9 + 1.75 * i, 0.9, 0.55) for i in range(4)},
}


def from_touch(event) -> bool:
    """A mouse event SDL made from a touch (handled as a touch instead)."""
    return bool(getattr(event, "touch", False))


class Button:
    """A round button: `held` ones count while a finger is on them (read with Touch.held); the
    others press a key once, as if typed (`key`: a pygame key name, `char`: its character)."""

    def __init__(self, name: str, spot: str, label: str, held: bool = True, key: str | None = None,
                 char: str = ""):
        self.name, self.spot, self.label, self.held, self.key, self.char = name, spot, label, held, key, char


class Touch:
    """The fingers on the screen and the buttons they hold."""

    def __init__(self, pygame, surface, shown: bool = False):
        self.pg, self.surface = pygame, surface
        self.shown = shown
        self.buttons: list = []
        self.fingers: dict = {}          # finger id -> (x, y, button name or None)
        self.font = None
        self.font_size = 0

    def layout(self, buttons: list):
        """Use these buttons (a list of Button) from now on."""
        if [b.name for b in buttons] != [b.name for b in self.buttons]:
            self.buttons = buttons
            self.fingers = {f: (x, y, None) for f, (x, y, _) in self.fingers.items()}

    def _geometry(self, button: Button) -> tuple:
        w, h = self.surface.get_size()
        right, bottom, across, down, size = SPOTS[button.spot]
        r = min(w, h) * PAD
        x = w - across * r if right else across * r
        y = h - down * r if bottom else down * r
        return x, y, r * size

    def button_at(self, x: float, y: float):
        best = None
        for b in self.buttons:
            cx, cy, r = self._geometry(b)
            d = math.hypot(x - cx, y - cy)
            if d <= r * 1.15 and (best is None or d < best[0]):
                best = (d, b)
        return best[1] if best else None

    def event(self, event) -> list:
        """What a touch event does: ("press", name), ("release", name), ("tap", (x, y)) for a
        touch away from the buttons, ("drag", (x, y)) while it moves, ("lift", (x, y))."""
        pg = self.pg
        kind = event.type
        if kind not in (pg.FINGERDOWN, pg.FINGERMOTION, pg.FINGERUP):
            return []
        self.shown = True
        w, h = self.surface.get_size()
        x, y = event.x * w, event.y * h
        out = []
        if kind == pg.FINGERDOWN:
            b = self.button_at(x, y)
            self.fingers[event.finger_id] = (x, y, b.name if b else None)
            out.append(("press", b.name) if b else ("tap", (x, y)))
            if b and b.key:                               # a key, as if typed
                pg.event.post(pg.event.Event(pg.KEYDOWN, key=getattr(pg, b.key), unicode=b.char, mod=0,
                                             scancode=0, from_touch=True))
        elif kind == pg.FINGERMOTION:
            _, _, held = self.fingers.get(event.finger_id, (x, y, None))
            if held is None:
                out.append(("drag", (x, y)))
                self.fingers[event.finger_id] = (x, y, None)
            else:                                         # sliding over a D-pad moves the hold
                b = self.button_at(x, y)
                name = b.name if b and b.held else held
                if name != held:
                    out += [("release", held), ("press", name)]
                self.fingers[event.finger_id] = (x, y, name)
        else:
            _, _, held = self.fingers.pop(event.finger_id, (x, y, None))
            out.append(("release", held) if held else ("lift", (x, y)))
        return out

    def held(self) -> set:
        """Names of the held buttons that are down now."""
        names = {b.name: b for b in self.buttons}
        return {name for _, _, name in self.fingers.values() if name and names.get(name) and names[name].held}

    def draw(self):
        if not self.shown or not self.buttons:
            return
        pg = self.pg
        w, h = self.surface.get_size()
        layer = pg.Surface((w, h), pg.SRCALPHA)
        down = {name for _, _, name in self.fingers.values() if name}
        for b in self.buttons:
            cx, cy, r = self._geometry(b)
            on = b.name in down
            pg.draw.circle(layer, (*(HOLD_RGB if on else BACK_RGB), 140 if on else 70), (int(cx), int(cy)), int(r))
            pg.draw.circle(layer, (*EDGE_RGB, 150), (int(cx), int(cy)), int(r), max(2, int(r * 0.05)))
            size = max(10, int(r * (0.9 if len(b.label) <= 2 else 0.55)))
            if self.font is None or self.font_size != size:
                self.font, self.font_size = pg.font.Font(None, size), size
            text = self.font.render(b.label, True, (20, 20, 30) if on else (235, 238, 250))
            if text.get_width() > 1.7 * r:
                scale = 1.7 * r / text.get_width()
                text = pg.transform.smoothscale(text, (int(1.7 * r), int(text.get_height() * scale)))
            layer.blit(text, (cx - text.get_width() / 2, cy - text.get_height() / 2))
        self.surface.blit(layer, (0, 0))


# Layouts used by the games
def dpad(*extra, vertical_only=False, horizontal_only=False, keys=False) -> list:
    """Arrow buttons: held (read each frame), or with `keys` pressing the arrow keys once."""
    spec = []
    if not horizontal_only:
        spec += [("up", "^", "K_UP"), ("down", "v", "K_DOWN")]
    if not vertical_only:
        spec += [("left", "<", "K_LEFT"), ("right", ">", "K_RIGHT")]
    return [Button(n, n, label, held=not keys, key=k if keys else None) for n, label, k in spec] + list(extra)


def top(*spec) -> list:
    """Small buttons along the top right, rightmost first: (label, pygame key name, character)."""
    return [Button(f"top{i + 1}", f"top{i + 1}", label, held=False, key=key, char=char)
            for i, (label, key, char) in enumerate(spec)]


BACK = ("ESC", "K_ESCAPE", "\x1b")
PAUSE = ("II", "K_p", "p")
