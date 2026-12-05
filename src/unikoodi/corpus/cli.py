"""unikoodi corpus — turn downloaded corpora into Units, read them and analyse them.

    unikoodi corpus books                         library/books/*.txt -> unit_library/books/
    unikoodi corpus books --world                 library/books/world/<lang>/ -> unit_library/books/world/
    unikoodi corpus wiki simplewiki               a Wikipedia dump -> unit_library/wikipedia/simplewiki.unit
    unikoodi corpus dataset tinystories           a document collection -> sharded Units
    unikoodi corpus article <unit> "Finland"      print one article and its path
    unikoodi corpus stats <unit>                  size, lengths, letters, words, branch layout
    unikoodi corpus emotions <unit>               emotions and colours of a sample of articles
    unikoodi corpus colour <folder>               attach an emotion colour to each .unit's header
    unikoodi corpus upgrade <folder>              format-1 files (a character per cell) -> words
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

from .. import paths
from .analysis import colour_units, corpus_emotions, corpus_stats, render_colours, render_emotions, render_stats
from .reading import find_article
from .sources import DATASETS, WIKI_NAMES, digest_books, digest_wiki, digest_world_books
from .writers import digest_documents


def _save_json(result, path):
    if path:
        Path(path).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"\nwrote {path}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="unikoodi corpus", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("wiki", help="digest a Wikipedia dump into a Unit")
    w.add_argument("name", choices=WIKI_NAMES)
    w.add_argument("--out")
    w.add_argument("--workers", type=int, default=3)
    w.add_argument("--max-articles", type=int)
    b = sub.add_parser("books", help="digest every library/books/*.txt into its own Unit")
    b.add_argument("--out")
    b.add_argument("--world", action="store_true", help="the multilingual library/books/world/ set instead")
    d = sub.add_parser("dataset", help="digest a document collection into sharded Units")
    d.add_argument("name", choices=sorted(DATASETS))
    d.add_argument("--out", help="folder (default unit_library/<name>)")
    d.add_argument("--max-docs", type=int, help="stop after this many documents (samples)")
    c = sub.add_parser("colour", help="attach an emotion colour to each .unit under a folder (in its header)")
    c.add_argument("folder")
    c.add_argument("--model", default=None, help="checkpoint (default models/emotion_color.pt)")
    c.add_argument("--windows", type=int, default=256)
    c.add_argument("--json", help="also save the results here")
    u = sub.add_parser("upgrade", help="upgrade format-1 .unit files under a folder to format 2 (words)")
    u.add_argument("folder")
    u.add_argument("--workers", type=int, default=4)
    a = sub.add_parser("article", help="print one article from a digested Unit")
    a.add_argument("unit")
    a.add_argument("title")
    s = sub.add_parser("stats", help="size, lengths, letters, words and branch layout of a digested Unit")
    s.add_argument("unit")
    s.add_argument("--json", help="also save the full result here")
    e = sub.add_parser("emotions", help="emotion and colour of a sample of article openings")
    e.add_argument("unit")
    e.add_argument("--model", default=None, help="checkpoint (default models/emotion_color.pt)")
    e.add_argument("--sample", type=int, default=3000)
    e.add_argument("--json", help="also save the full result here")
    args = ap.parse_args(argv)
    model = Path(getattr(args, "model", None) or paths.models_dir() / "emotion_color.pt")

    if args.cmd == "wiki":
        digest_wiki(args.name, args.out, args.workers, args.max_articles)
    elif args.cmd == "books":
        digest_world_books(args.out) if args.world else digest_books(args.out)
    elif args.cmd == "dataset":
        docs, description = DATASETS[args.name]
        stream = docs() if not args.max_docs else itertools.islice(docs(), args.max_docs)
        digest_documents(args.name, stream, Path(args.out) if args.out else paths.units_dir() / args.name,
                         {"description": description})
    elif args.cmd == "colour":
        results = colour_units(sorted(Path(args.folder).rglob("*.unit")), model, args.windows)
        print(render_colours(results))
        _save_json(results, args.json)
    elif args.cmd == "upgrade":
        from .upgrade import upgrade_folder
        done = upgrade_folder(args.folder, args.workers)
        print(f"upgraded {done['upgraded']} files, {len(done['errors'])} errors")
        if done["errors"]:
            sys.exit(1)
    elif args.cmd == "stats":
        result = corpus_stats(Path(args.unit))
        print(render_stats(result))
        _save_json(result, args.json)
    elif args.cmd == "emotions":
        result = corpus_emotions(Path(args.unit), model, args.sample)
        print(render_emotions(result))
        _save_json(result, args.json)
    else:
        entry, text = find_article(Path(args.unit), args.title)
        if entry is None:
            sys.exit(f"no article titled {args.title!r}")
        print(f"path {'.'.join(map(str, entry['path']))}  start {entry['start']}  length {entry['length']}\n")
        print(text)


if __name__ == "__main__":
    main()
