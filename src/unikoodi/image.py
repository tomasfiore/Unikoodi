"""Pictures as Units: any common image format <-> a compressed one-character-per-pixel string.

    unit = Unit.from_image("photo.jpg")                 # 125 x 125, 64 colours -> depth-6 Unit
    unit = Unit.from_image("photo.png", side=625, mode="rgb4096")
    unit.to_image(scale=4).save("back.png")

    unikoodi image photo.jpg --side 125 --mode rgb64 --out photo.unit --preview p.png

Layout
------
The picture is fitted (aspect kept, letterboxed) into a square of side 5**m, so it has
25**m pixels: a Unit of depth 2m. A pixel's path interleaves its row and column digits,

    path = (y1, x1, y2, x2, ..., ym, xm)        y = y1 y2 ... ym and x = x1 x2 ... xm in base 5

so every two levels of the tree split an area of the picture into a 5 x 5 grid: each
node is a square tile, each depth-2 node a 5 x 5 pixel tile, and nearby pixels share
branches the way nearby characters do in a text Unit.

Compression
-----------
Besides shrinking to 5**m pixels a side, each pixel becomes one character of a mode's
alphabet (the alphabets don't overlap, and none contains the Unit pad " "):

    rgb64     2 bits per channel, Floyd-Steinberg dithered   Base64 letters (ASCII)    1 byte/pixel
    rgb4096   4 bits per channel                             CJK U+4E00..U+4EFF+...    3 bytes/pixel
    gray256   8-bit grey                                     Braille U+2800..U+28FF    3 bytes/pixel

Decoding finds the mode from the characters, so a Unit carries everything needed to
redraw its picture. Reads whatever Pillow opens: PNG, JPEG, GIF (first frame), BMP,
WebP, TIFF, ICO, AVIF and more.
"""
from __future__ import annotations

import argparse
from functools import cache, lru_cache
from pathlib import Path

from .unit import BRANCH, Unit

SIDES = [BRANCH ** m for m in range(1, 6)]  # 5, 25, 125, 625, 3125
B64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
LEVELS4 = (0, 85, 170, 255)                 # the four values of a 2-bit channel

MODES = {
    # mode: (alphabet size, character for value v)
    "rgb64": (64, lambda v: B64[v]),
    "rgb4096": (4096, lambda v: chr(0x4E00 + v)),
    "gray256": (256, lambda v: chr(0x2800 + v)),
}


def _decode_char(c: str):
    """(mode, value) of one pixel character."""
    o = ord(c)
    if 0x4E00 <= o < 0x4E00 + 4096:
        return "rgb4096", o - 0x4E00
    if 0x2800 <= o < 0x2900:
        return "gray256", o - 0x2800
    i = B64.find(c)
    if i >= 0:
        return "rgb64", i
    raise ValueError(f"{c!r} is not a pixel character")


@cache
def pixel_order(side: int) -> list:
    """(row, column) of each character of a picture Unit, in text order.

    Character i has path digits d0 d1 ... d(2m-1); the even digits spell its row and the
    odd digits its column in base 5.
    """
    if side not in SIDES:
        raise ValueError(f"side must be one of {SIDES}")
    m = SIDES.index(side) + 1
    out = []
    for i in range(side * side):
        path = Unit.path_at(i, 2 * m)
        y = x = 0
        for k in range(m):
            y = y * BRANCH + path[2 * k]
            x = x * BRANCH + path[2 * k + 1]
        out.append((y, x))
    return out


def _open(source):
    from PIL import Image
    if isinstance(source, Image.Image):
        return source
    img = Image.open(source)
    img.load()
    return img


def _fit(img, side: int, background):
    """RGB picture letterboxed into side x side, transparency flattened onto `background`."""
    from PIL import Image, ImageOps
    img = ImageOps.exif_transpose(img)          # phone photos: respect their rotation
    if img.mode in ("RGBA", "LA", "P", "PA") or "transparency" in img.info:
        rgba = img.convert("RGBA")
        flat = Image.new("RGB", rgba.size, background)
        flat.paste(rgba, mask=rgba.getchannel("A"))
        img = flat
    return ImageOps.pad(img.convert("RGB"), (side, side), method=Image.Resampling.LANCZOS,
                        color=background)


@lru_cache(maxsize=1)
def _palette64():
    from PIL import Image
    pal = Image.new("P", (1, 1))
    colours = [c for r in LEVELS4 for g in LEVELS4 for b in LEVELS4 for c in (r, g, b)]
    pal.putpalette(colours + [0] * (768 - len(colours)))   # index = 16*r2 + 4*g2 + b2
    return pal


def image_to_text(source, side: int = 125, mode: str = "rgb64", background=(0, 0, 0),
                  dither: bool | None = None) -> str:
    """The picture as 25**m characters (side = 5**m), one per pixel, in Unit path order.

    `dither` (rgb64 only) trades exact colours for smooth gradients; by default it is on
    from 125 pixels a side, where the eye averages the pattern, and off below.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {sorted(MODES)}")
    from PIL import Image
    img = _fit(_open(source), side, tuple(background))
    _, char = MODES[mode]
    if dither is None:
        dither = side >= 125
    if mode == "rgb64":
        values = img.quantize(palette=_palette64(),
                              dither=Image.Dither.FLOYDSTEINBERG if dither else Image.Dither.NONE)
        px = values.load()
        value = lambda y, x: px[x, y]  # noqa: E731
    elif mode == "rgb4096":
        px = img.load()
        q = lambda c: (c * 15 + 127) // 255  # noqa: E731
        value = lambda y, x: (q(px[x, y][0]) << 8) | (q(px[x, y][1]) << 4) | q(px[x, y][2])  # noqa: E731
    else:
        px = img.convert("L").load()
        value = lambda y, x: px[x, y]  # noqa: E731
    return "".join(char(value(y, x)) for y, x in pixel_order(side))


def text_to_image(text: str, background=(0, 0, 0)):
    """Redraw a picture Unit's text. Missing pixels (a shortened text) take `background`."""
    from PIL import Image
    depth = Unit.depth_for(len(text))
    side = BRANCH ** ((depth + 1) // 2)
    pixels = [tuple(background)] * (side * side)
    mode = None
    for i, c in enumerate(text):
        if c == " ":
            continue
        m, v = _decode_char(c)
        if mode is None:
            mode = m
        elif m != mode:
            raise ValueError(f"mixed pixel alphabets ({mode} and {m})")
        if m == "rgb64":
            pixels[i] = (LEVELS4[v >> 4], LEVELS4[(v >> 2) & 3], LEVELS4[v & 3])
        elif m == "rgb4096":
            pixels[i] = ((v >> 8) * 17, ((v >> 4) & 15) * 17, (v & 15) * 17)
        else:
            pixels[i] = (v, v, v)
    img = Image.new("RGB", (side, side))
    px = img.load()
    for i, (y, x) in enumerate(pixel_order(side)):
        px[x, y] = pixels[i]
    return img


def from_image(source, side: int = 125, mode: str = "rgb64", background=(0, 0, 0),
               dither: bool | None = None) -> Unit:
    """A Unit holding the picture: see the module docstring for layout and modes."""
    return Unit(image_to_text(source, side, mode, background, dither))


def to_image(unit: Unit, scale: int = 1, background=(0, 0, 0)):
    """The picture a Unit holds, optionally enlarged `scale` times with crisp pixels."""
    from PIL import Image
    img = text_to_image(unit.text, background)
    return img.resize((img.width * scale, img.height * scale), Image.Resampling.NEAREST) if scale > 1 else img


def main(argv=None):
    ap = argparse.ArgumentParser(prog="unikoodi image", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--side", type=int, default=125, choices=SIDES)
    ap.add_argument("--mode", default="rgb64", choices=sorted(MODES))
    ap.add_argument("--out", help="write the Unit to this .unit file")
    ap.add_argument("--preview", help="write the decoded picture to this image file")
    ap.add_argument("--scale", type=int, default=4, help="preview enlargement")
    args = ap.parse_args(argv)
    unit = from_image(args.image, args.side, args.mode)
    size = Path(args.image).stat().st_size
    utf8 = len(unit.text.encode("utf-8"))
    print(f"{args.image}: {unit.depth()}-deep Unit, {len(unit):,} pixels as characters, "
          f"{utf8:,} bytes UTF-8 ({utf8 / size:.1%} of the {size:,}-byte file)")
    if args.out:
        unit.save(args.out)
        print(f"wrote {args.out}")
    if args.preview:
        to_image(unit, args.scale).save(args.preview)
        print(f"wrote {args.preview}")


if __name__ == "__main__":
    main()
