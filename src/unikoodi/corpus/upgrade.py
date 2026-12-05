"""Upgrading format-1 .unit files (one character per cell) to format 2 (one word per cell).

A format-1 text body is already a format-2 text body: the same UTF-8 text, now read as
words. So a text file is upgraded in place: one streaming pass counts its words (and the
first word and word count of each document in its index), then the fixed-size header is
rewritten. The body, and so its checksum, stays as it is. Files of typed cells (Private Use
Area characters standing for ints, bools, unorms and empty cells, as in the chess Units) are
rewritten with a cells body. A text that merely contains a few such characters (icon fonts
on web pages do) stays text: a file counts as typed only when they are TYPED_SHARE of it.

    unikoodi corpus upgrade unit_library            every format-1 file under the folder
"""
from __future__ import annotations

import codecs
import hashlib
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .. import cells as _cells
from ..unit import HEADER_SIZE, Unit, _encode_header, _read_header

CHUNK = 1 << 24                         # bytes read at a time
TYPED = re.compile("[\ue000-\ue1ff]")   # format-1 typed cells
TYPED_SHARE = 0.01                      # chess positions: about 6% of cells are typed


def _read_index(path: Path) -> list:
    index = path.with_suffix(".index.jsonl")
    if not index.exists():
        return []
    with open(index, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_index(path: Path, entries: list, depth: int):
    index = path.with_suffix(".index.jsonl")
    tmp = index.with_suffix(".jsonl.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for e in entries:
            e["path"] = list(Unit.path_at(e["cell"], depth))
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    os.replace(tmp, index)


def _chars(path: Path):
    """The body's text in pieces, and its SHA-256 as the last item."""
    sha = hashlib.sha256()
    decoder = codecs.getincrementaldecoder("utf-8")()
    with open(path, "rb") as f:
        f.seek(HEADER_SIZE)
        while data := f.read(CHUNK):
            sha.update(data)
            yield decoder.decode(data)
        yield decoder.decode(b"", final=True)
    yield sha


def _upgrade_typed(path: Path, header: dict, entries: list) -> dict:
    unit = Unit.load(path)
    new = unit.save(path, extra=header.get("extra"))
    for e in entries:   # one cell per character before and after
        e["cell"], e["cells"] = e["start"], e["length"]
    if entries:
        _write_index(path, entries, new["depth"])
    return new


def upgrade_unit(path) -> dict | None:
    """Upgrade one .unit file to format 2; returns its new header, or None if already format 2."""
    path = Path(path)
    with open(path, "rb") as f:
        header = _read_header(f)
    if header["format"] != 1:
        return None
    entries = _read_index(path)
    # Document ends (0) sort before starts (1) at the same offset.
    events = sorted([(e["start"], 1, k) for k, e in enumerate(entries)]
                    + [(e["start"] + e["length"], 0, k) for k, e in enumerate(entries)])
    counter, pos, at, opening, typed = _cells.WordCounter(), 0, 0, [], 0
    for piece in _chars(path):
        if not isinstance(piece, str):
            sha = piece.hexdigest()
            break
        typed += len(TYPED.findall(piece))
        base, end = pos, pos + len(piece)
        while True:
            # Feed up to the next document start or end inside this piece, so each document's
            # first word and word count come out as DocumentWriter would have written them.
            cut = events[at][0] if at < len(events) and events[at][0] <= end else end
            head = piece[pos - base:cut - base]
            if head:
                cell = counter.feed(head)
                for k in opening:
                    entries[k]["cell"] = cell
                opening = []
                pos = cut
            if not (at < len(events) and events[at][0] == pos):
                break
            _, is_start, k = events[at]
            at += 1
            if is_start:
                opening.append(k)
                entries[k]["cell"] = counter.count  # until its first word is fed
            else:
                if k in opening:  # an empty document
                    opening.remove(k)
                entries[k]["cells"] = counter.count - entries[k]["cell"]
    if sha != header["sha256"]:
        raise ValueError(f"{path}: content does not match its checksum")
    if typed and typed >= TYPED_SHARE * pos:
        return _upgrade_typed(path, header, entries)
    if at != len(events):
        raise ValueError(f"{path}: the index reaches past the end of the text")
    words = counter.count
    new = {"format": 2, "length": words, "depth": Unit.depth_for(words), "body": "text",
           "chars": pos, "sha256": sha, "extra": header.get("extra", {})}
    if entries:
        _write_index(path, entries, new["depth"])
    with open(path, "r+b") as f:     # last: until now the file still reads as format 1
        f.write(_encode_header(new))
    return new


def _one(path: str):
    try:
        return path, upgrade_unit(path), None
    except Exception as e:  # report and go on with the other files
        return path, None, f"{type(e).__name__}: {e}"


def upgrade_folder(folder, workers: int = 4) -> dict:
    """Upgrade every format-1 .unit file under `folder`, biggest first; prints one line per file."""
    paths = sorted((p for p in Path(folder).rglob("*.unit") if Unit.peek(p)["format"] == 1),
                   key=lambda p: -p.stat().st_size)
    print(f"{len(paths)} format-1 files under {folder}", flush=True)
    done = {"upgraded": 0, "errors": {}}
    with ProcessPoolExecutor(workers) as pool:
        for path, header, error in pool.map(_one, map(str, paths)):
            if error:
                done["errors"][path] = error
                print(f"  ERROR {path}: {error}", flush=True)
            else:
                done["upgraded"] += 1
                body = header["body"]
                size = f'{header.get("chars", 0):,} chars -> ' if body == "text" else ""
                print(f"  {path}: {size}{header['length']:,} {'words' if body == 'text' else 'cells'}",
                      flush=True)
    return done
