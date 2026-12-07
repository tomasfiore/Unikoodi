"""Unit Screen: what is on this machine's monitor, drawn with unipixels (unitpixel.py).

    python examples/unitscreen.py                      # grab the screen -> unitscreen.png
    python examples/unitscreen.py --show               # and look at it in a window (any key closes)
    python examples/unitscreen.py photo.png -o out.png # any picture instead of the screen

The screen is grabbed through the desktop's screenshot portal (GNOME, KDE and others, Wayland or
X11; the desktop may ask once for permission and keeps its own copy in your Pictures folder), or
else with Pillow. The picture is resampled onto a grid of about 640 unipixels across (--across), each one a
palette colour at one of 8 opacities, and painted as an LED panel. The frame is also kept as a Unit
of palette codes, one cell per unipixel (unitscreen.unit next to the picture).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import time
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import numpy as np
import pygame
from unitpixel import Unipixels

PORTAL = ("--session", "--dest", "org.freedesktop.portal.Desktop")


def _pictures_dir() -> Path:
    try:
        out = subprocess.run(["xdg-user-dir", "PICTURES"], capture_output=True, text=True).stdout.strip()
        if out:
            return Path(out)
    except OSError:
        pass
    return Path.home() / "Pictures"


def grab_portal(timeout: float = 30.0) -> Path:
    """A screenshot through org.freedesktop.portal.Screenshot: the path of the file it saved.

    The portal answers with a signal sent only to the connection that asked, which `gdbus call`
    closes at once, so the file is found instead: the new picture in the Pictures folder."""
    folder = _pictures_dir()
    before = {p: p.stat().st_mtime for p in folder.glob("*.png")}
    subprocess.run(["gdbus", "call", *PORTAL, "--object-path", "/org/freedesktop/portal/desktop",
                    "--method", "org.freedesktop.portal.Screenshot.Screenshot", "", "{'interactive': <false>}"],
                   capture_output=True, check=True, timeout=10)
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        new = [p for p in folder.glob("*.png") if before.get(p) != p.stat().st_mtime]
        if new:
            path = max(new, key=lambda p: p.stat().st_mtime)
            size = -1
            while size != path.stat().st_size:                     # until it is written whole
                size = path.stat().st_size
                time.sleep(0.2)
            return path
        time.sleep(0.2)
    raise RuntimeError("the screenshot portal saved no picture (no permission?)")


def grab() -> np.ndarray:
    """The monitor's picture as RGB (h, w, 3), uint8."""
    try:
        return load(grab_portal())
    except (OSError, subprocess.SubprocessError, RuntimeError):
        from PIL import ImageGrab  # X11, macOS, Windows
        return np.asarray(ImageGrab.grab().convert("RGB"))


def load(path) -> np.ndarray:
    from PIL import Image
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def unipixel_picture(rgb: np.ndarray, across: int = Unipixels.TARGET) -> tuple:
    """(a pygame Surface of the picture drawn in unipixels, the frame as a Unit of palette codes)."""
    h, w, _ = rgb.shape
    surface = pygame.Surface((w, h))
    pygame.surfarray.blit_array(surface, np.ascontiguousarray(rgb.swapaxes(0, 1)))
    screen = Unipixels()
    screen.TARGET = across
    screen.on = True
    screen.present(pygame, surface)
    return surface, screen.unit


def show(surface) -> None:
    """The picture in a window, fitted to the display; any key or click closes it."""
    pygame.display.init()
    info = pygame.display.Info()
    w, h = surface.get_size()
    scale = min(1.0, 0.9 * info.current_w / w, 0.9 * info.current_h / h)
    window = pygame.display.set_mode((int(w * scale), int(h * scale)))
    pygame.display.set_caption("Unit Screen")
    window.blit(pygame.transform.smoothscale(surface, window.get_size()) if scale < 1 else surface, (0, 0))
    pygame.display.flip()
    while True:
        event = pygame.event.wait()
        if event.type in (pygame.QUIT, pygame.KEYDOWN, pygame.MOUSEBUTTONDOWN):
            break
    pygame.display.quit()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Draw the monitor's picture (or any picture) with unipixels.")
    ap.add_argument("picture", nargs="?", help="a picture file instead of the screen")
    ap.add_argument("-o", "--out", default="unitscreen.png", help="where to save the unipixel picture")
    ap.add_argument("--across", type=int, default=640,
                    help="about this many unipixels across (the arcade uses 360; at least 3 px each)")
    ap.add_argument("--show", action="store_true", help="show it in a window")
    args = ap.parse_args(argv)
    rgb = load(args.picture) if args.picture else grab()
    surface, unit = unipixel_picture(rgb, args.across)
    out = Path(args.out)
    pygame.image.save(surface, str(out))
    unit.save(out.with_suffix(".unit"), extra={"kind": "unipixels", "source": args.picture or "screen"})
    screen = Unipixels()
    screen.TARGET = args.across
    cols, rows, p = screen.grid(*surface.get_size())
    print(f"{cols} x {rows} unipixels of {p} px -> {out} (and {out.with_suffix('.unit')})")
    if args.show:
        show(surface)


if __name__ == "__main__":
    main()
