"""Reading digested Units piece by piece, without loading them whole.

A digested collection is a .unit file with a text body: its UTF-8 text is the Unit's words
joined, so it streams as plain text. The index's `start`/`length` are character offsets.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..unit import HEADER_SIZE, Unit


def _text_body(unit_path: Path):
    header = Unit.peek(unit_path)
    if header.get("body", "text") != "text":
        raise ValueError(f"{unit_path} holds packed cells, not text; load it with Unit.load")


def iter_articles(unit_path: Path, wanted=None):
    """(index entry, article text) in file order, streamed: memory stays small for any size.

    `wanted`: optional set of article numbers (0-based, index order) to yield; others are skipped.
    """
    import codecs
    decoder = codecs.getincrementaldecoder("utf-8")()
    buf, buf_start = "", 0  # buf holds characters buf_start .. buf_start+len(buf)
    remaining = len(wanted) if wanted is not None else None
    _text_body(unit_path)
    with open(unit_path, "rb") as f, open(Path(unit_path).with_suffix(".index.jsonl"), encoding="utf-8") as index:
        f.seek(HEADER_SIZE)
        for n, line in enumerate(index):
            if remaining == 0:
                return
            if wanted is not None:
                if n not in wanted:
                    continue
                remaining -= 1
            entry = json.loads(line)
            start, end = entry["start"], entry["start"] + entry["length"]
            if start > buf_start + len(buf):          # skip ahead without keeping the gap
                buf_start += len(buf)
                buf = ""
                while buf_start + len(buf) < start:
                    chunk = decoder.decode(f.read(1 << 22))
                    if not chunk:
                        return
                    if buf_start + len(chunk) <= start:
                        buf_start += len(chunk)
                    else:
                        buf = chunk
            buf, buf_start = buf[start - buf_start:], start
            while len(buf) < end - start:
                chunk = decoder.decode(f.read(1 << 22))
                if not chunk:
                    break
                buf += chunk
            yield entry, buf[:end - start]


def iter_chunks(unit_path: Path, size: int = 1 << 24):
    """The Unit's text in pieces of about `size` bytes, decoded incrementally."""
    import codecs
    decoder = codecs.getincrementaldecoder("utf-8")()
    _text_body(unit_path)
    with open(unit_path, "rb") as f:
        f.seek(HEADER_SIZE)
        while data := f.read(size):
            yield decoder.decode(data)


def find_article(unit_path: Path, title: str):
    """(index entry, article text) for a title, streaming only up to that article."""
    index_path = Path(unit_path).with_suffix(".index.jsonl")
    with open(index_path, encoding="utf-8") as f:
        for n, line in enumerate(f):
            if json.loads(line)["title"].lower() == title.lower():
                return next(iter_articles(unit_path, {n}))
    return None, None
