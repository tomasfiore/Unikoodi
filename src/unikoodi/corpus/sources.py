"""Corpus sources: Wikipedia dumps, Project Gutenberg books, TinyStories, parquet datasets."""
from __future__ import annotations

import bz2
import itertools
import json
import multiprocessing as mp
import time
import xml.etree.ElementTree as ET
from pathlib import Path

from .. import paths
from ..licences import book_copyright
from ..unit import UnitWriter, header_chars
from .text import _DISAMBIGUATION, book_text, clean_text, clean_wikitext, gutenberg_meta, repair_mojibake
from .writers import DocumentWriter

WIKI_NAMES = ("simplewiki", "fiwiki", "enwiki")


BATCH = 2000     # pages handed to the worker pool at a time


MIN_CHARS = 200  # shorter bodies are stubs or leftovers of templates


def iter_wiki_pages(path: Path):
    """(title, markup) for main-namespace, non-redirect pages, streamed from a .xml.bz2 dump."""
    with bz2.open(path, "rb") as f:
        context = ET.iterparse(f, events=("start", "end"))
        _, root = next(context)
        ns = root.tag[:root.tag.index("}") + 1] if root.tag.startswith("{") else ""
        for event, elem in context:
            if event != "end" or elem.tag != f"{ns}page":
                continue
            title = elem.findtext(f"{ns}title") or ""
            namespace = elem.findtext(f"{ns}ns")
            redirect = elem.find(f"{ns}redirect") is not None
            text = elem.findtext(f"{ns}revision/{ns}text") or ""
            root.clear()  # keep memory flat
            if namespace == "0" and not redirect and "(disambiguation)" not in title \
                    and "(täsmennyssivu)" not in title and not _DISAMBIGUATION.search(text):
                yield title, text


def _clean_page(page):
    title, markup = page
    try:
        body = clean_wikitext(markup)
    except Exception:  # a page the parser cannot handle is skipped, not fatal
        return title, ""
    return title, body


def digest_wiki(name: str, out: Path | None = None, workers: int = 3, max_articles: int | None = None):
    """Digest a Wikipedia dump into one .unit file plus an article index."""
    src = paths.wiki_dump(name)
    out = Path(out) if out else paths.units_dir() / "wikipedia" / f"{name}.unit"
    t0, kept, seen = time.time(), 0, 0
    extra = {"source": name, "dump": src.name, "dump_bytes": src.stat().st_size,
             "format": "Title\\n\\nbody, articles separated by \\n\\n\\n", "created": time.time()}
    pages = iter_wiki_pages(src)
    with mp.Pool(workers, initializer=_lower_priority) as pool, DocumentWriter(out, extra) as doc:
        while not (max_articles and kept >= max_articles):
            batch = list(itertools.islice(pages, BATCH))  # bounded: never queue the whole dump
            if not batch:
                break
            for title, body in pool.map(_clean_page, batch, chunksize=32):
                seen += 1
                if len(body) < MIN_CHARS or (max_articles and kept >= max_articles):
                    continue
                doc.add(clean_text(title), body)
                kept += 1
            rate = seen / (time.time() - t0)
            print(f"[{name}] {seen} pages read, {kept} articles, {doc.length / 1e6:.1f}M chars, "
                  f"{rate:.0f} pages/s", flush=True)
    header = doc.writer.header
    print(f"[{name}] done: {kept} articles from {seen} pages, {header_chars(header):,} characters, "
          f"{header['length']:,} words, depth {header['depth']}, {time.time() - t0:.0f}s -> {out}")
    return header


def _lower_priority():
    import os
    os.nice(10)


def catalogue_authors(title: str) -> str | None:
    """The Gutenberg catalogue's "Authors" entry (with life years) for a title, if the catalogue
    (library/books/world/pg_catalog.csv, fetched by scripts/download_world_books.py) is present."""
    import csv
    catalogue = paths.data_dir() / "books" / "world" / "pg_catalog.csv"
    if not catalogue.exists() or not title:
        return None
    want = title.strip().lower()
    with open(catalogue, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["Type"] == "Text" and row["Title"].split("\n")[0].strip().lower() == want:
                return row["Authors"]
    return None


def digest_books(out_dir: Path | None = None) -> list:
    """Every library/books/*.txt as its own .unit file, with title/author/language in the header.

    The header's "copyright" says whether the book is public domain in life+70 countries too
    (see unikoodi.licences.book_copyright); commercial training uses only those.
    """
    out_dir = Path(out_dir) if out_dir else paths.units_dir() / "books"
    out_dir.mkdir(parents=True, exist_ok=True)
    headers = []
    for path in sorted((paths.data_dir() / "books").glob("*.txt")):
        raw = path.read_text(encoding="utf-8", errors="replace")
        meta = gutenberg_meta(raw)
        status = book_copyright(catalogue_authors(meta.get("title", "")), raw[:5000])
        with UnitWriter(out_dir / f"{path.stem}.unit",
                        extra={"source": "gutenberg", "file": path.name, **meta, "copyright": status}) as w:
            w.write(book_text(raw))
        header = w.header
        headers.append(header)
        print(f"{path.stem:<26} {header_chars(header):>9,} chars {header['length']:>9,} words  "
              f"depth {header['depth']:>2}  "
              f"{status:<13} {header['extra'].get('title', '')[:40]}")
    return headers


def digest_world_books(out_dir: Path | None = None) -> list:
    """library/books/world/<lang>/<id>.txt -> unit_library/books/world/<lang>/<id>.unit.

    Title, authors, language, era and year come from the download manifest.
    """
    src = paths.data_dir() / "books" / "world"
    out_dir = Path(out_dir) if out_dir else paths.units_dir() / "books" / "world"
    manifest = json.loads((src / "manifest.json").read_text(encoding="utf-8"))
    headers, skipped = [], []
    for book in manifest:
        raw = (src / book["file"]).read_text(encoding="utf-8", errors="replace")
        text = repair_mojibake(book_text(raw), book["language"])
        if len(text) < 1000:  # a stub or a file that is mostly licence
            skipped.append(book["title"])
            continue
        dest = out_dir / book["language"] / f"{book['id']}.unit"
        dest.parent.mkdir(parents=True, exist_ok=True)
        with UnitWriter(dest, extra={"source": "gutenberg", "id": book["id"], "title": book["title"][:200],
                                     "authors": book["authors"][:200], "language": book["language"],
                                     "era": book["era"], "year": book["year"],
                                     "copyright": book_copyright(book["authors"], raw[:5000])}) as w:
            w.write(text)
        headers.append(w.header)
    print(f"digested {len(headers)} books into {out_dir}" + (f"; skipped {len(skipped)} near-empty" if skipped else ""))
    return headers


def iter_tinystories(path: Path):
    """Stories from a TinyStories .txt file (separated by <|endoftext|> lines).

    The official validation file opens with the tail of a cut-off story; a first story that
    starts lowercase is such a fragment and is skipped.
    """
    story, first = [], True
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.strip() == "<|endoftext|>":
                text = "".join(story).strip()
                if text and not (first and text[0].islower()):
                    yield "", text
                story, first = [], False
            else:
                story.append(line)
    text = "".join(story).strip()
    if text and not (first and text[0].islower()):
        yield "", text


def iter_parquet(folder: Path, text_col: str = "text", title_col: str | None = None):
    """Documents from every *.parquet file in a folder, streamed batch by batch."""
    import pyarrow.parquet as pq
    for path in sorted(Path(folder).glob("*.parquet")):
        cols = [text_col] + ([title_col] if title_col else [])
        for batch in pq.ParquetFile(path).iter_batches(columns=cols, batch_size=2048):
            data = batch.to_pydict()
            titles = data[title_col] if title_col else [""] * len(data[text_col])
            yield from zip(titles, data[text_col])


_TINY = ("llm", "tinystories")
DATASETS = {  # name: (documents, description)
    "tinystories": (lambda: iter_tinystories(paths.data_dir().joinpath(*_TINY, "TinyStoriesV2-GPT4-train.txt")),
                    "TinyStories V2 (GPT-4) training stories"),
    "tinystories-valid": (lambda: iter_tinystories(paths.data_dir().joinpath(*_TINY, "TinyStoriesV2-GPT4-valid.txt")),
                          "TinyStories V2 (GPT-4) validation stories"),
    "fineweb-edu": (lambda: iter_parquet(paths.data_dir() / "llm" / "fineweb_edu_10BT", title_col="url"),
                    "FineWeb-Edu sample-10BT (educational web pages; title = URL)"),
    "openwebtext": (lambda: iter_parquet(paths.data_dir() / "llm" / "openwebtext"), "OpenWebText"),
}
