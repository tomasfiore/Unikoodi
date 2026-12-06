"""Gamepads for Unit Arcade: the left stick or the D-pad steer like the arrow keys, the face buttons
are "a" (jump, launch, choose), Start pauses and Back / Select goes back to the menu.

Pads can be plugged in and out while the arcade runs. Buttons are numbered differently from pad
to pad; these numbers fit the common Xbox-style layout SDL reports, and the face buttons all act
alike, so most pads work without setup.
"""
from __future__ import annotations

DEADZONE = 0.5
FACE = {0, 1, 2, 3}                    # A B X Y (or their places on other pads)
BACK, START = {6, 8}, {7, 9}           # Xbox-style numbering, then the older DirectInput one


class Gamepads:
    def __init__(self, pygame):
        self.pygame, self.pads = pygame, {}
        try:
            pygame.joystick.init()
            for i in range(pygame.joystick.get_count()):
                self._open(i)
        except Exception:                               # no joystick support (some browsers)
            pass

    def _open(self, index: int):
        try:
            pad = self.pygame.joystick.Joystick(index)
            pad.init()
            self.pads[pad.get_instance_id()] = pad
        except Exception:
            pass

    def event(self, event) -> str | None:
        """Keep track of pads; a button pressed: "a", "start" or "back" (else None)."""
        pg = self.pygame
        if event.type == getattr(pg, "JOYDEVICEADDED", -1):
            self._open(event.device_index)
        elif event.type == getattr(pg, "JOYDEVICEREMOVED", -1):
            self.pads.pop(event.instance_id, None)
        elif event.type == pg.JOYBUTTONDOWN:
            if event.button in FACE:
                return "a"
            if event.button in START:
                return "start"
            if event.button in BACK:
                return "back"
        return None

    def held(self, which: int | None = None) -> set:
        """Directions held ("up", "down", "left", "right") on every pad, or on the `which`-th one."""
        pads = list(self.pads.values())
        if which is not None:
            pads = pads[which:which + 1]
        out = set()
        for pad in pads:
            try:
                x, y = (pad.get_axis(0), pad.get_axis(1)) if pad.get_numaxes() >= 2 else (0.0, 0.0)
                if pad.get_numhats():
                    hx, hy = pad.get_hat(0)
                    x, y = x + hx, y - hy                   # a hat's up is +1, a stick's is -1
            except Exception:
                continue
            if x < -DEADZONE:
                out.add("left")
            if x > DEADZONE:
                out.add("right")
            if y < -DEADZONE:
                out.add("up")
            if y > DEADZONE:
                out.add("down")
        return out

    def button_held(self) -> bool:
        """A face button is down on any pad (a held jump)."""
        for pad in self.pads.values():
            try:
                if any(pad.get_button(b) for b in FACE if b < pad.get_numbuttons()):
                    return True
            except Exception:
                continue
        return False

    def buttons(self) -> set:
        """The numbers of the buttons held down, on any pad."""
        out = set()
        for pad in self.pads.values():
            try:
                out |= {b for b in range(pad.get_numbuttons()) if pad.get_button(b)}
            except Exception:
                continue
        return out
