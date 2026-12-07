"""Pictures as Units, fitted to a 5**m square: one Colour cell per pixel (lossy).

    unit = Unit.from_image("photo.jpg")                 # 125 x 125, 64 colours -> depth-6 Unit
    unit = Unit.from_image("photo.png", side=625, mode="rgb4096")
    unit.to_image(scale=4).save("back.png")

    unikoodi image photo.jpg --side 125 --mode rgb64 --out photo.unit --preview p.png

For an exact copy of a picture at its own size, use Unit.from_picture (unikoodi.picture).

Layout
------
The picture is fitted (aspect kept, letterboxed) into a square of side 5**m, so it has
25**m pixels: a Unit of depth 2m. A pixel's path interleaves its row and column digits,

    path = (y1, x1, y2, x2, ..., ym, xm)        y = y1 y2 ... ym and x = x1 x2 ... xm in base 5

so every two levels of the tree split an area of the picture into a 5 x 5 grid: each
node is a square tile, each depth-2 node a 5 x 5 pixel tile, and nearby pixels share
branches the way nearby words do in a text Unit.

Colours
-------
Each pixel is one Colour cell, reduced to a mode's palette:

    rgb64     2 bits per channel, Floyd-Steinberg dithered from 125 px
    rgb4096   4 bits per channel
    gray256   8-bit grey

`to_characters` spells a picture Unit as one character per pixel from the mode's
alphabet (Base64 letters, CJK U+4E00.., Braille U+2800..), for models that read text.
Reads whatever Pillow opens: PNG, JPEG, GIF (first frame), BMP, WebP, TIFF, ICO, AVIF and more.
"""
from __future__ import annotations

import argparse
from functools import cache, lru_cache
from itertools import chain
from pathlib import Path

from .cells import Colour
from .unit import BRANCH, Unit

SIDES = [BRANCH ** m for m in range(1, 6)]  # 5, 25, 125, 625, 3125
B64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
LEVELS4 = (0, 85, 170, 255)                 # the four values of a 2-bit channel

MODES = {
    # mode: (palette size, character for palette index v)
    "rgb64": (64, lambda v: B64[v]),
    "rgb4096": (4096, lambda v: chr(0x4E00 + v)),
    "gray256": (256, lambda v: chr(0x2800 + v)),
}


def _quantise(rgb, mode: str) -> int:
    """Palette index of an (r, g, b) colour in `mode`."""
    r, g, b = rgb[:3]
    if mode == "rgb64":
        q = lambda c: (c * 3 + 127) // 255  # noqa: E731
        return (q(r) << 4) | (q(g) << 2) | q(b)
    if mode == "rgb4096":
        q = lambda c: (c * 15 + 127) // 255  # noqa: E731
        return (q(r) << 8) | (q(g) << 4) | q(b)
    return (r * 299 + g * 587 + b * 114 + 500) // 1000


def _palette_colour(v: int, mode: str) -> Colour:
    if mode == "rgb64":
        return Colour(LEVELS4[v >> 4], LEVELS4[(v >> 2) & 3], LEVELS4[v & 3])
    if mode == "rgb4096":
        return Colour((v >> 8) * 17, ((v >> 4) & 15) * 17, (v & 15) * 17)
    return Colour(v, v, v)


@cache
def pixel_grid(side: int):
    """(rows, columns) of every cell of a picture Unit, in cell order, as numpy arrays.

    Cell i has path digits d0 d1 ... d(2m-1); the even digits spell its row and the odd
    digits its column in base 5.
    """
    import numpy as np
    if side not in SIDES:
        raise ValueError(f"side must be one of {SIDES}")
    m = SIDES.index(side) + 1
    i = np.arange(side * side, dtype=np.int64)
    y = np.zeros_like(i)
    x = np.zeros_like(i)
    for level in range(m):                       # digit pairs (y_k, x_k), outermost first
        pair = (i // BRANCH ** (2 * (m - 1 - level))) % (BRANCH * BRANCH)
        y = y * BRANCH + pair // BRANCH
        x = x * BRANCH + pair % BRANCH
    y.flags.writeable = x.flags.writeable = False
    return y, x


@cache
def pixel_order(side: int) -> list:
    """(row, column) of each cell of a picture Unit, in cell order (see pixel_grid)."""
    y, x = pixel_grid(side)
    return list(zip(y.tolist(), x.tolist()))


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


def image_to_colours(source, side: int = 125, mode: str = "rgb64", background=(0, 0, 0),
                     dither: bool | None = None) -> list:
    """The picture as 25**m Colour cells (side = 5**m), one per pixel, in Unit path order.

    `dither` (rgb64 only) trades exact colours for smooth gradients; by default it is on
    from 125 pixels a side, where the eye averages the pattern, and off below.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {sorted(MODES)}")
    from PIL import Image
    img = _fit(_open(source), side, tuple(background))
    if dither is None:
        dither = side >= 125
    import numpy as np
    if mode == "rgb64":
        values = np.asarray(img.quantize(palette=_palette64(),
                                         dither=Image.Dither.FLOYDSTEINBERG if dither else Image.Dither.NONE))
    else:
        values = _quantise_array(np.asarray(img, dtype=np.int64), mode)
    ys, xs = pixel_grid(side)
    order = values[ys, xs].tolist()
    palette = {v: _palette_colour(v, mode) for v in set(order)}
    return [palette[v] for v in order]


def _quantise_array(rgb, mode: str):
    """_quantise for a whole picture (H x W x 3 ints) at once."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    if mode == "rgb64":
        q = lambda c: (c * 3 + 127) // 255  # noqa: E731
        return (q(r) << 4) | (q(g) << 2) | q(b)
    if mode == "rgb4096":
        q = lambda c: (c * 15 + 127) // 255  # noqa: E731
        return (q(r) << 8) | (q(g) << 4) | q(b)
    return (r * 299 + g * 587 + b * 114 + 500) // 1000


def colours_to_image(cells, background=(0, 0, 0)):
    """Redraw a picture Unit's cells. Missing pixels (empty or past the end) take `background`."""
    import numpy as np
    from PIL import Image
    cells = list(cells)
    depth = Unit.depth_for(len(cells))
    side = BRANCH ** ((depth + 1) // 2)
    back = Colour(*tuple(background)[:3])
    kinds = set(map(type, cells))
    if not kinds <= {Colour, type(None)}:
        bad = next(c for c in cells if c is not None and not isinstance(c, Colour))
        raise ValueError(f"a picture cell must be a Colour, not {bad!r}")
    if type(None) in kinds:
        cells = [back if c is None else c for c in cells]
    out = np.empty((side, side, 3), np.uint8)
    out[:] = back[:3]
    ys, xs = pixel_grid(side)
    if cells:                                    # Colour cells are 4-tuples: stream their channels
        rgba = np.fromiter(chain.from_iterable(cells), np.uint8, count=4 * len(cells)).reshape(-1, 4)
        out[ys[:len(cells)], xs[:len(cells)]] = rgba[:, :3]
    return Image.fromarray(out)


def from_image(source, side: int = 125, mode: str = "rgb64", background=(0, 0, 0),
               dither: bool | None = None) -> Unit:
    """A Unit holding the picture: see the module docstring for layout and modes."""
    return Unit._make(image_to_colours(source, side, mode, background, dither))


def to_image(unit: Unit, scale: int = 1, background=(0, 0, 0)):
    """The picture a Unit holds, optionally enlarged `scale` times with crisp pixels."""
    from PIL import Image
    img = colours_to_image(unit.cells, background)
    return img.resize((img.width * scale, img.height * scale), Image.Resampling.NEAREST) if scale > 1 else img


def to_characters(unit: Unit, mode: str = "rgb64") -> str:
    """One character per pixel from the mode's alphabet (empty cells become spaces)."""
    _, char = MODES[mode]
    return "".join(" " if c is None else char(_quantise(c, mode)) for c in unit.cells)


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
    packed = len(unit.to_bytes())
    print(f"{args.image}: {unit.depth()}-deep Unit, {len(unit):,} Colour cells, "
          f"{packed:,} bytes packed ({packed / size:.1%} of the {size:,}-byte file)")
    if args.out:
        unit.save(args.out)
        print(f"wrote {args.out}")
    if args.preview:
        to_image(unit, args.scale).save(args.preview)
        print(f"wrote {args.preview}")


if __name__ == "__main__":
    main()
