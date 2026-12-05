"""Talking through Units: every message is a Unit, saved as a .unit file.

You write in the viewer's talk page (`unikoodi viewer`, then /talk): your words fill the cells of
your cube, and cells you paint become Colour cells. Claude reads your messages and answers with
Units of its own, which fill the other cube. A message is at most a depth-6 Unit, the
25 x 25 x 25 cube.

    unikoodi talk read [--since N]           messages from N on (default: all), as text and cells
    unikoodi talk wait [--after N]           block until a message from you arrives after N; print it
    unikoodi talk reply "text" [--paint I=#rrggbb ...]   answer as Claude

Messages live in unit_library/talk/ as <time>-<author>.unit (author "you" or "claude"); their
order is the thread. Each file's header records the author, the time and the painted cells.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from . import cells as _cells
from . import paths
from .unit import Unit

CUBE = 5 ** 6
AUTHORS = ("you", "claude")


def talk_dir() -> Path:
    return paths.units_dir() / "talk"


def message_unit(text: str = "", paint: dict | None = None) -> Unit:
    """A message as a Unit: the text's words from the first cell on, and painted cells (cell
    index -> colour) as Colour cells, over any word that was there."""
    values = list(_cells.tokenize(text))
    for index, colour in (paint or {}).items():
        index = int(index)
        if not 0 <= index < CUBE:
            raise ValueError(f"cell {index} is outside the cube (0-{CUBE - 1})")
        values += [None] * (index + 1 - len(values))
        values[index] = _cells.colour(colour)
    if len(values) > CUBE:
        raise ValueError(f"the message is {len(values):,} cells; a cube holds {CUBE:,}")
    if not any(v is not None for v in values):
        raise ValueError("an empty message")
    return Unit.from_values(values)


def send(text: str = "", paint: dict | None = None, author: str = "you") -> dict:
    """Save a message; returns it as `messages` does."""
    if author not in AUTHORS:
        raise ValueError(f"author must be one of {AUTHORS}")
    unit = message_unit(text, paint)
    folder = talk_dir()
    folder.mkdir(parents=True, exist_ok=True)
    stamp = time.time_ns()
    path = folder / f"{stamp}-{author}.unit"
    tmp = folder / f".{stamp}-{author}.tmp"
    unit.save(tmp, extra={"author": author, "time": stamp / 1e9,
                          "painted": sorted(int(i) for i in (paint or {}))})
    os.replace(tmp, path)
    return _describe(len(_files()) - 1, path)


def _files() -> list:
    folder = talk_dir()
    return sorted(folder.glob("*.unit")) if folder.exists() else []


def _describe(n: int, path: Path) -> dict:
    header = Unit.peek(path)
    unit = Unit.load(path)
    return {"n": n, "author": header["extra"].get("author", path.stem.split("-")[-1]),
            "time": header["extra"].get("time"), "depth": unit.depth(), "text": unit.text,
            "cells": [_cells.to_json(c) for c in unit.cells],
            "painted": header["extra"].get("painted", [])}


def messages(since: int = 0) -> list:
    """The thread from message `since` on: number, author, time, text, cells (JSON-safe)."""
    return [_describe(n, path) for n, path in enumerate(_files()) if n >= since]


def wait(after: int | None = None, author: str = "you", timeout: float | None = None,
         poll: float = 1.0) -> dict | None:
    """The first message by `author` numbered after `after` (default: after the last message),
    waiting for it to arrive; None on timeout."""
    if after is None:
        after = len(_files()) - 1
    start = time.monotonic()
    while timeout is None or time.monotonic() - start < timeout:
        for n, path in enumerate(_files()):
            if n > after and path.stem.endswith(f"-{author}"):
                return _describe(n, path)
        time.sleep(poll)
    return None


def _show(m: dict) -> str:
    painted = [f"{i}={m['cells'][i]['colour']}" for i in m["painted"]
               if i < len(m["cells"]) and isinstance(m["cells"][i], dict)]
    lines = [f"#{m['n']} {m['author']} · {len(m['cells'])} cells · depth {m['depth']}",
             f"text: {m['text']!r}"]
    if painted:
        lines.append("painted: " + " ".join(painted))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="unikoodi talk", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("read", help="print the thread")
    r.add_argument("--since", type=int, default=0)
    r.add_argument("--json", action="store_true")
    w = sub.add_parser("wait", help="wait for your next message and print it")
    w.add_argument("--after", type=int)
    w.add_argument("--timeout", type=float)
    p = sub.add_parser("reply", help="answer as Claude")
    p.add_argument("text", nargs="?", default="")
    p.add_argument("--paint", action="append", default=[], metavar="CELL=#RRGGBB")
    args = ap.parse_args(argv)
    if args.cmd == "read":
        thread = messages(args.since)
        print(json.dumps(thread, ensure_ascii=False) if args.json else "\n\n".join(map(_show, thread)))
    elif args.cmd == "wait":
        m = wait(args.after, timeout=args.timeout)
        if m is None:
            raise SystemExit("no message")
        print(_show(m))
    else:
        paint = dict(item.split("=", 1) for item in args.paint)
        print(_show(send(args.text, paint, author="claude")))


if __name__ == "__main__":
    main()
