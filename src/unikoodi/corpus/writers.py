"""Writing document collections as .unit files with an article index, optionally in shards."""
from __future__ import annotations

import json
import time
from pathlib import Path

from ..unit import Unit, UnitWriter
from .text import clean_text

SEPARATOR = "\n\n\n"  # between documents in a digested Unit


class DocumentWriter:
    """Documents into one .unit file plus its index, one JSON line per document:

        title    the document's title ("" when it has none)
        start    character offset of the document in the file's text, and `length` in characters
        cell     index of its first word cell, and `cells` its number of words
        path     the Unit path of its first word at the file's final depth

    Documents are "Title\\n\\nbody" (or just the body when there is no title), separated by
    SEPARATOR. Paths depend on the final depth, so they are added to the index on close.
    """

    def __init__(self, out: Path, extra: dict):
        self.out = Path(out)
        self.out.parent.mkdir(parents=True, exist_ok=True)
        self.index_path = self.out.with_suffix(".index.jsonl")
        self.index_tmp = self.index_path.with_suffix(".jsonl.tmp")
        self.writer = UnitWriter(self.out, extra=extra)
        self.index = open(self.index_tmp, "w", encoding="utf-8")
        self.count = 0

    @property
    def length(self) -> int:
        return self.writer.length

    def add(self, title: str, body: str):
        doc = f"{title}\n\n{body}" if title else body
        if self.count:
            self.writer.write(SEPARATOR)
        start = self.writer.write(doc)
        cell = self.writer.last_cell
        self.index.write(json.dumps({"title": title, "start": start, "length": len(doc), "cell": cell,
                                     "cells": self.writer.cell_count() - cell}, ensure_ascii=False) + "\n")
        self.count += 1

    def close(self) -> dict:
        self.writer.close()
        self.index.close()
        depth = self.writer.header["depth"]
        with open(self.index_tmp, encoding="utf-8") as src, open(self.index_path, "w", encoding="utf-8") as dst:
            for line in src:
                entry = json.loads(line)
                entry["path"] = list(Unit.path_at(entry["cell"], depth))
                dst.write(json.dumps(entry, ensure_ascii=False) + "\n")
        self.index_tmp.unlink()
        return self.writer.header

    def abort(self):
        self.writer.abort()
        self.index.close()
        self.index_tmp.unlink(missing_ok=True)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_):
        self.abort() if exc_type else self.close()


SHARD_CHARS = 5 ** 12  # 244,140,625 characters (about 50 million words, a depth-11 Unit) per shard


MIN_FREE_BYTES = 3 * 2 ** 30  # stop digesting (cleanly) rather than fill the disk


class DiskFull(Exception):
    pass


def _check_disk(folder: Path):
    import shutil
    free = shutil.disk_usage(folder).free
    if free < MIN_FREE_BYTES:
        raise DiskFull(f"only {free / 2**30:.1f} GB free on the disk holding {folder}")


def digest_documents(name: str, docs, out_dir: Path, extra: dict | None = None,
                     shard_chars: int | None = SHARD_CHARS) -> list:
    """(title, body) documents -> out_dir/<name>-00000.unit, -00001.unit, ... (+ index each).

    A new shard starts once the current one holds `shard_chars` characters, so shards stay
    loadable; with shard_chars=None everything goes into out_dir/<name>.unit.
    """
    out_dir = Path(out_dir)
    headers, shard, t0, total = [], 0, time.time(), 0
    current = None

    def open_shard():
        path = out_dir / (f"{name}-{shard:05d}.unit" if shard_chars else f"{name}.unit")
        return DocumentWriter(path, {**(extra or {}), "source": name, "shard": shard, "created": time.time()})

    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        for title, body in docs:
            body = clean_text(body)
            if not body:
                continue
            if current is None:
                _check_disk(out_dir)
                current = open_shard()
            current.add(title, body)
            total += 1
            if total % 20000 == 0:
                _check_disk(out_dir)
            if shard_chars and current.length >= shard_chars:
                headers.append(current.close())
                print(f"[{name}] shard {shard}: {headers[-1]['chars']:,} chars, {headers[-1]['length']:,} words, "
                      f"{total:,} documents so far, "
                      f"{time.time() - t0:.0f}s", flush=True)
                shard, current = shard + 1, None
    except DiskFull as e:
        # Keep everything written so far: close the open shard as a valid (shorter) Unit.
        if current:
            headers.append(current.close())
        print(f"[{name}] STOPPED, disk nearly full ({e}); {len(headers)} complete shard(s) kept, "
              f"{total:,} documents", flush=True)
        return headers
    except BaseException:
        if current:
            current.abort()
        raise
    if current:
        headers.append(current.close())
    print(f"[{name}] done: {total:,} documents in {len(headers)} Unit(s), "
          f"{sum(h['chars'] for h in headers):,} characters, {sum(h['length'] for h in headers):,} words, "
          f"{time.time() - t0:.0f}s")
    return headers
