"""Pictures as Units, losslessly: every pixel of the original comes back.

    unit = Unit.from_picture("painting.jpg")     # any size, RGB or RGBA
    unit.to_picture().save("back.png")           # identical pixels
    unit.save("painting.unit")                   # compact binary cells

    unikoodi picture painting.jpg --out painting.unit --check

The codec ("upc", Unit picture code, version 1)
-----------------------------------------------
The picture is cut into 5 x 5 pixel **tiles**, and the tiles are laid out on a square grid
of side 5**t like the pixels of `unikoodi.image`: a tile's path interleaves the digits of
its row and column, so every two levels of the tree split an area of the picture into a
5 x 5 grid of areas. One cell holds one tile:

    None      the tile lies wholly outside the picture (the grid is square, pictures are not)
    Colour    every pixel of the tile has this colour
    int       the tile's pixels, entropy-coded as one big integer (below)

The Unit has depth 2t + 1. Branch 0 is a header — the cells "picture", "upc", 1, width,
height, "RGB" or "RGBA" — and branch 1 is the tile grid; the other branches are empty.

Pixels are coded like lossless JPEG-LS without its context modelling:

1. **Colour transform** G, R-G, B-G (mod 256), plus A: the differences of the channels of a
   grey or near-grey picture are close to zero.
2. **Prediction** of each transformed value from its left (a), upper (b) and upper-left (c)
   neighbours with the median edge detector: min(a, b) if c >= max(a, b), max(a, b) if
   c <= min(a, b), else a + b - c. The neighbours are in the same or earlier tiles in tree
   order, because tree order never visits a tile before the tiles above or left of it.
3. **Residuals** (value - prediction, mod 256, read as -128..127) are zigzag-folded to
   0..255 and **Rice-coded** per tile and channel with the k (0-6) that makes them
   shortest: all quotients v >> k in unary first, then all k-bit remainders. The code 7
   marks a channel whose residuals are all zero (the colour differences of a grey
   picture): it takes no further bits.

A tile's integer is the bit string  1 | k_0 … k_n (3 bits each) | channel 0 | channel 1 | …
read as a binary number; the leading 1 keeps leading zero bits. Encoding and decoding work
on all tiles at once with numpy; decoding rebuilds the pixels one anti-diagonal at a time. Pixels of an edge tile
that fall outside the picture are coded as zero residuals.

How small it gets depends on the picture: flat areas cost one Colour cell per tile, while
photographs and film grain cost close to what their noise demands — roughly PNG's size,
sometimes better, sometimes worse. JPEGs decode to noisy pixels, so a lossless copy of one
is several times larger than the JPEG file.

Needs Pillow and numpy.
"""
from __future__ import annotations

import argparse
import io
import time
from functools import cache
from pathlib import Path

from .cells import Colour
from .unit import BRANCH, Unit

TILE = 5
HEADER = ("picture", "upc", 1)
K_BITS = 3
ZERO = (1 << K_BITS) - 1   # the k code meaning "every residual of this channel is 0"; k is 0-6


@cache
def _grid(t: int):
    """(rows, cols) of every cell of a tile grid of side 5**t, in tree order (numpy arrays)."""
    import numpy as np
    i = np.arange(BRANCH ** (2 * t), dtype=np.int64)
    y = np.zeros_like(i)
    x = np.zeros_like(i)
    for level in range(t):  # digit pairs (y_k, x_k), outermost first
        shift = BRANCH ** (2 * (t - 1 - level))
        pair = (i // shift) % (BRANCH * BRANCH)
        y = y * BRANCH + pair // BRANCH
        x = x * BRANCH + pair % BRANCH
    return y, x


def _tiles_side(width: int, height: int) -> int:
    """Smallest t with a 5**t x 5**t tile grid covering the picture (at least 1)."""
    tiles = -(-max(width, height) // TILE)
    t = 1
    while BRANCH ** t < tiles:
        t += 1
    return t


def _open(source):
    from PIL import Image, ImageOps
    img = source if isinstance(source, Image.Image) else Image.open(source)
    img.load()
    img = ImageOps.exif_transpose(img)
    alpha = img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info)
    return img.convert("RGBA" if alpha else "RGB")


def _forward(px):
    """RGB(A) uint8 -> transformed channels G, R-G, B-G (, A), uint8."""
    import numpy as np
    out = np.empty_like(px)
    out[..., 0] = px[..., 1]
    out[..., 1] = px[..., 0] - px[..., 1]
    out[..., 2] = px[..., 2] - px[..., 1]
    if px.shape[2] == 4:
        out[..., 3] = px[..., 3]
    return out


def _inverse(tx):
    import numpy as np
    out = np.empty_like(tx)
    out[..., 1] = tx[..., 0]
    out[..., 0] = tx[..., 1] + tx[..., 0]
    out[..., 2] = tx[..., 2] + tx[..., 0]
    if tx.shape[2] == 4:
        out[..., 3] = tx[..., 3]
    return out


def _med(a, b, c):
    import numpy as np
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    return np.where(c >= hi, lo, np.where(c <= lo, hi, a + b - c))


def _predict(p):
    """MED prediction of every value of p (H x W x C, int16) from its neighbours."""
    import numpy as np
    a = np.zeros_like(p)
    b = np.zeros_like(p)
    c = np.zeros_like(p)
    a[:, 1:], b[1:, :], c[1:, 1:] = p[:, :-1], p[:-1, :], p[:-1, :-1]
    b[0, 1:] = c[0, 1:] = a[0, 1:]     # first row: predict from the left
    a[1:, 0] = c[1:, 0] = b[1:, 0]     # first column: predict from above
    return _med(a, b, c)


def _pack_tiles(vals, ks) -> list:
    """Rice-code tiles: vals (m, ch, n) zigzag residuals, ks (m, ch) k codes -> m ints.

    All tiles are written into one bit array at once, then cut into one int per tile.
    """
    import numpy as np
    m, ch, n = vals.shape
    vals = vals.astype(np.int32)
    active = ks != ZERO
    k = np.where(active, ks, 0).astype(np.int32)
    q = np.where(active[..., None], vals >> k[..., None], 0)
    seg = np.where(active, q.sum(-1) + n + n * k, 0)                        # bits per channel
    length = 1 + K_BITS * ch + seg.sum(-1)                                  # bits per tile
    pad = (-length) % 8                                                     # zeros in front: whole bytes
    size = length + pad
    offset = np.concatenate([[0], np.cumsum(size)[:-1]])
    total = int(size.sum())
    pos_t = np.int64 if total >= 2 ** 31 else np.int32
    base = (offset + pad).astype(pos_t)
    bits = np.zeros(total, np.uint8)
    bits[base] = 1                                                          # the leading 1
    shifts = np.arange(K_BITS - 1, -1, -1)
    kpos = base[:, None, None] + 1 + np.arange(ch, dtype=pos_t)[None, :, None] * K_BITS + np.arange(K_BITS)
    bits[kpos.ravel()] = ((ks[..., None] >> shifts) & 1).ravel()
    start = (base[:, None] + 1 + K_BITS * ch + np.cumsum(seg, 1) - seg).astype(pos_t)   # (m, ch)
    # unary quotients: value j's run of q ones starts after the earlier runs and their stop bits
    step = (q + 1).ravel()
    before = (np.cumsum(step) - step).reshape(q.shape)                      # a flat cumsum is fast
    run = (start[..., None] + before - before[..., :1]).astype(pos_t)
    qa, ra = q.ravel(), run.ravel()
    nonzero = qa > 0
    qa, ra = qa[nonzero], ra[nonzero]
    first = np.cumsum(qa) - qa                                              # where each run's ones begin
    ones = np.arange(int(qa.sum()), dtype=pos_t) + np.repeat((ra - first).astype(pos_t), qa)
    bits[ones] = 1
    rem = start + q.sum(-1) + n                                             # remainders follow
    for kv in range(1, ZERO):
        sel = active & (ks == kv)
        if sel.any():
            low = np.unpackbits(vals[sel].astype(np.uint8)[..., None], axis=-1)[..., 8 - kv:]  # (s, n, kv)
            pos = rem[sel][:, None] + np.arange(n * kv, dtype=pos_t)
            bits[pos.ravel()] = low.reshape(len(pos), -1).ravel()
    data = np.packbits(bits).tobytes()
    return [int.from_bytes(data[o:o + s], "big") for o, s in zip((offset // 8).tolist(), (size // 8).tolist())]


def _unpack_tiles(ints, ch: int, n: int):
    """Inverse of _pack_tiles: m ints -> (m, ch, n) zigzag residuals."""
    import numpy as np
    m = len(ints)
    length = np.array([c.bit_length() for c in ints], np.int64)
    size = (length + 7) // 8 * 8
    data = b"".join(c.to_bytes(s, "big") for c, s in zip(ints, (size // 8).tolist()))
    bits = np.unpackbits(np.frombuffer(data, np.uint8))
    base = np.concatenate([[0], np.cumsum(size)[:-1]]) + size - length
    kpos = base[:, None, None] + 1 + np.arange(ch)[None, :, None] * K_BITS + np.arange(K_BITS)
    ks = (bits[kpos].astype(np.int64) << np.arange(K_BITS - 1, -1, -1)).sum(-1)
    zeros = np.flatnonzero(bits == 0)
    start = base + 1 + K_BITS * ch
    out = np.zeros((m, ch, n), np.int64)
    for c in range(ch):
        k = ks[:, c]
        active = k != ZERO
        first = np.searchsorted(zeros, start)
        stops = zeros[np.minimum(first[:, None] + np.arange(n), len(zeros) - 1)]   # the n stop bits
        q = stops - np.concatenate([start[:, None] - 1, stops[:, :-1]], 1) - 1
        rem = stops[:, -1] + 1
        kk = np.where(active, k, 0)
        vals = q << kk[:, None]
        for kv in range(1, ZERO):
            sel = active & (k == kv)
            if sel.any():
                pos = rem[sel][:, None, None] + np.arange(n)[None, :, None] * kv + np.arange(kv)
                vals[sel] |= (bits[pos].astype(np.int64) << np.arange(kv - 1, -1, -1)).sum(-1)
        out[:, c] = np.where(active[:, None], vals, 0)
        start = np.where(active, rem + n * kk, start)
    return out


def _tile_index(t: int, th: int, tw: int):
    """Grid cell index of every tile (th x tw array)."""
    import numpy as np
    gy, gx = _grid(t)
    valid = (gy < th) & (gx < tw)
    index = np.empty((th, tw), np.int64)
    index[gy[valid], gx[valid]] = np.flatnonzero(valid)
    return index


def encode(source) -> Unit:
    """A picture (path, file or PIL image) as a Unit that `decode` turns back into it exactly."""
    import numpy as np
    img = _open(source)
    w, h, mode = img.width, img.height, img.mode
    px = np.asarray(img, dtype=np.uint8)
    ch, n = px.shape[2], TILE * TILE
    t = _tiles_side(w, h)
    th, tw = -(-h // TILE), -(-w // TILE)

    tx = _forward(px).astype(np.int16)
    z = ((tx - _predict(tx)) & 255).astype(np.int64)                 # residual mod 256
    z = np.where(z < 128, z * 2, (256 - z) * 2 - 1)                   # zigzag: 0, -1, 1, -2 … -> 0..255
    zp = np.zeros((th * TILE, tw * TILE, ch), np.int64)
    zp[:h, :w] = z
    tiles = zp.reshape(th, TILE, tw, TILE, ch).transpose(0, 2, 4, 1, 3).reshape(th, tw, ch, n)
    # bits of each k per tile and channel: unary quotients + stop bits + remainders
    costs = np.stack([(tiles >> k).sum(-1) + n * (1 + k) for k in range(ZERO)])
    best_k = np.where(tiles.any(-1), costs.argmin(0), ZERO)          # th x tw x ch

    pp = np.zeros((th * TILE, tw * TILE, ch), np.uint8)
    pp[:h, :w] = px
    pix = pp.reshape(th, TILE, tw, TILE, ch).transpose(0, 2, 1, 3, 4)  # th x tw x 5 x 5 x ch
    inside = np.zeros((th * TILE, tw * TILE), bool)
    inside[:h, :w] = True
    inside = inside.reshape(th, TILE, tw, TILE).transpose(0, 2, 1, 3)
    flat = ((pix == pix[:, :, :1, :1]) | ~inside[..., None]).all((2, 3, 4))

    index = _tile_index(t, th, tw)
    cells = [None] * BRANCH ** (2 * t)
    for y, x in zip(*np.nonzero(flat)):
        cells[index[y, x]] = Colour(*pix[y, x, 0, 0].tolist())
    coded = ~flat
    for i, v in zip(index[coded].tolist(), _pack_tiles(tiles[coded], best_k[coded])):
        cells[i] = v
    head = [*HEADER, w, h, mode]
    return Unit._make(head + [None] * (len(cells) - len(head)) + cells)   # all valid cells already


def info(unit: Unit) -> dict:
    """width, height, mode and tile-grid side of a picture Unit; raises if it is not one."""
    head = unit.cells[:6]
    if tuple(head[:3]) != HEADER or unit.depth() % 2 == 0:
        raise ValueError("not a picture Unit (made by Unit.from_picture)")
    return {"width": head[3], "height": head[4], "mode": head[5], "t": (unit.depth() - 1) // 2}


def decode(unit: Unit):
    """The picture a Unit made by `encode` holds, as a PIL image."""
    import numpy as np
    from PIL import Image
    meta = info(unit)
    w, h, mode, t = meta["width"], meta["height"], meta["mode"], meta["t"]
    ch, n = len(mode), TILE * TILE
    th, tw = -(-h // TILE), -(-w // TILE)
    H, W = th * TILE, tw * TILE

    grid = unit.cells_at(BRANCH ** (2 * t), BRANCH ** (2 * t))
    index = _tile_index(t, th, tw)
    tile_cells = [grid[i] for i in index.ravel().tolist()]
    flat = np.array([isinstance(c, Colour) for c in tile_cells]).reshape(th, tw)
    coded = [c for c in tile_cells if not isinstance(c, Colour)]
    if any(type(c) is not int for c in coded):
        raise ValueError("a tile holds neither a Colour nor a coded int")
    colours = np.zeros((th, tw, ch), np.uint8)
    if flat.any():
        colours[flat] = [c[:ch] for c in tile_cells if isinstance(c, Colour)]
    tiles = np.zeros((th, tw, ch, n), np.int64)
    if coded:
        tiles[~flat] = _unpack_tiles(coded, ch, n)
    z = tiles.reshape(th, tw, ch, TILE, TILE).transpose(0, 3, 1, 4, 2).reshape(H, W, ch)
    known = np.repeat(np.repeat(flat, TILE, 0), TILE, 1)              # pixels of flat tiles
    known_px = np.repeat(np.repeat(colours, TILE, 0), TILE, 1)


    res = np.where(z % 2 == 0, z // 2, -(z + 1) // 2)  # unfold zigzag
    known_tx = _forward(known_px).astype(np.int16)
    p = np.zeros((H, W, ch), np.int16)
    # Rebuild along anti-diagonals: every value's left, upper and upper-left neighbours lie
    # on earlier diagonals, so each diagonal is one vectorised step.
    for d in range(H + W - 1):
        ys = np.arange(max(0, d - W + 1), min(H, d + 1))
        xs = d - ys
        a = np.where((xs > 0)[:, None], p[ys, np.maximum(xs - 1, 0)], 0)
        b = np.where((ys > 0)[:, None], p[np.maximum(ys - 1, 0), xs], 0)
        c = np.where(((ys > 0) & (xs > 0))[:, None], p[np.maximum(ys - 1, 0), np.maximum(xs - 1, 0)], 0)
        top, left = (ys == 0)[:, None], (xs == 0)[:, None]
        b = np.where(top, a, b)
        c = np.where(top, a, c)
        a = np.where(left & ~top, b, a)
        c = np.where(left & ~top, b, c)
        pred = _med(a, b, c)
        p[ys, xs] = np.where(known[ys, xs][:, None], known_tx[ys, xs], (pred + res[ys, xs]) & 255)
    px = _inverse(p.astype(np.uint8))[:h, :w]
    return Image.fromarray(np.ascontiguousarray(px))


def stats(unit: Unit) -> dict:
    """Tile counts and sizes of a picture Unit."""
    meta = info(unit)
    t = meta["t"]
    grid = unit.cells_at(BRANCH ** (2 * t), BRANCH ** (2 * t))
    flat = sum(isinstance(c, Colour) for c in grid)
    coded = sum(type(c) is int for c in grid)
    return {**meta, "cells": len(unit), "flat_tiles": flat, "coded_tiles": coded,
            "bytes": len(unit.to_bytes()), "raw_bytes": meta["width"] * meta["height"] * len(meta["mode"])}


def png_size(img) -> int:
    buf = io.BytesIO()
    img.save(buf, "PNG", optimize=True)
    return buf.tell()


def main(argv=None):
    ap = argparse.ArgumentParser(prog="unikoodi picture", description=__doc__.split("\n\n")[0])
    ap.add_argument("images", nargs="+")
    ap.add_argument("--out", help="write the Unit here (one image), or into this folder (several)")
    ap.add_argument("--check", action="store_true", help="decode again and compare every pixel")
    ap.add_argument("--png", action="store_true", help="compare the size with an optimised PNG")
    args = ap.parse_args(argv)
    for name in args.images:
        t0 = time.time()
        unit = encode(name)
        s = stats(unit)
        line = (f"{name}: {s['width']}x{s['height']} {s['mode']}, depth {unit.depth()}, "
                f"{s['coded_tiles']:,} coded + {s['flat_tiles']:,} flat tiles, {s['bytes']:,} bytes "
                f"({s['bytes'] / s['raw_bytes']:.1%} of raw, file {Path(name).stat().st_size:,})")
        if args.png:
            line += f", PNG {png_size(_open(name)):,}"
        line += f", {time.time() - t0:.1f}s"
        if args.check:
            same = decode(unit).tobytes() == _open(name).tobytes()
            line += ", exact" if same else ", MISMATCH"
        print(line, flush=True)
        if args.out:
            out = Path(args.out)
            if len(args.images) > 1 or out.is_dir() or out.suffix != ".unit":
                out.mkdir(parents=True, exist_ok=True)
                out = out / (Path(name).stem + ".unit")
            unit.save(out, extra={"source": Path(name).name, "codec": "upc1"})


if __name__ == "__main__":
    main()
