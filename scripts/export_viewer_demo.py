"""Export the emotion model's readings of some Wikipedia articles for the static viewer demo.

The demo (web/viewer-demo/) runs without a server and without the model: it shows what the
model made of each article, read once here. Run this where the model and the digested
Wikipedia Units are, then commit web/viewer-demo/data/:

    python scripts/export_viewer_demo.py                        # the default titles + 10 random per wiki
    python scripts/export_viewer_demo.py --random 20 --seed 7   # more random articles
    python scripts/export_viewer_demo.py --titles "Finland,Sauna" --random 0
    python scripts/export_viewer_demo.py --checkpoint models/research/emotion_color.pt

It reads unit_library/wikipedia/*.unit (made by `unikoodi corpus wiki`): a simplewiki or enwiki
Unit gives English articles, fiwiki Finnish ones. Each article becomes data/<id>.json: its word
cells (at most --max-cells, one 25 x 25 x 25 cube by default) and, for every node of its tree,
the final layer's probabilities for the nine labels in thousandths. data/index.json lists the
articles and records the model: checkpoint, stage, step, licence mode, thresholds and colours.

Wikipedia text is CC BY-SA 4.0: the demo links every article to its page and says so.
"""
from __future__ import annotations

import argparse
import datetime
import json
import random
import re
import sys
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from unikoodi import paths  # noqa: E402
from unikoodi.cells import tokenize  # noqa: E402
from unikoodi.unit import Unit  # noqa: E402

OUT = ROOT / "web" / "viewer-demo" / "data"
CUBE = 5 ** 6
LABELS = ["anger", "anticipation", "disgust", "fear", "joy", "sadness", "surprise", "trust", "neutral"]

# Articles worth reading for their feelings, in both languages; the ones a wiki lacks are skipped.
TITLES = {
    "en": ["Love", "War", "Music", "Death", "Friendship", "Christmas", "Earthquake", "Chocolate",
           "Finland", "Sauna", "Hope", "Fear", "Happiness", "Titanic", "Moon landing", "Dog"],
    "fi": ["Rakkaus", "Sota", "Musiikki", "Kuolema", "Ystävyys", "Joulu", "Maanjäristys", "Suklaa",
           "Suomi", "Sauna", "Toivo", "Pelko", "Onnellisuus", "Titanic", "Kuu", "Koira"],
}
SKIP = re.compile(r"^(List of|Luettelo|Lista |Index of)|\((disambiguation|täsmennyssivu)\)", re.I)


def wiki_language(path: Path) -> tuple[str, str]:
    """(language code, Wikipedia host) for a digested dump: simplewiki-3.unit -> ("en", "simple")."""
    name = path.stem.split("-")[0].lower()
    site = name[:-4] if name.endswith("wiki") else name
    return ("en" if site in ("simple", "en") else site), site


def article_url(host: str, title: str) -> str:
    return f"https://{host}.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}"


def slug(text: str) -> str:
    s = re.sub(r"[^\w]+", "-", text.lower(), flags=re.UNICODE).strip("-")
    return s or "article"


def choose(index_lines: list, titles: list, n_random: int, rng: random.Random, min_chars: int) -> list:
    """Article numbers to export: every title found (in that order), then n_random others long
    enough to read, never lists or disambiguation pages."""
    by_title = {}
    for n, entry in enumerate(index_lines):
        by_title.setdefault(entry["title"].lower(), n)
    chosen = [by_title[t.lower()] for t in titles if t.lower() in by_title]
    pool = [n for n, e in enumerate(index_lines)
            if n not in chosen and e.get("length", 0) >= min_chars and not SKIP.search(e["title"])]
    chosen += rng.sample(pool, min(n_random, len(pool)))
    return chosen


def cut(text: str, max_cells: int) -> tuple[str, bool]:
    """The text's first max_cells word cells, ended at the last sentence or paragraph if cut."""
    words = tokenize(text)
    if len(words) <= max_cells:
        return text.strip(), False
    words = words[:max_cells]
    for i in range(len(words) - 1, len(words) // 2, -1):
        if words[i] in (".", "!", "?") or "\n" in words[i]:
            words = words[:i + 1]
            break
    return "".join(words).strip(), True


def permille(rows) -> list:
    return [int(round(float(v) * 1000)) for row in rows for v in row]


def export_article(colourer, title: str, text: str, lang: str, host: str, max_cells: int) -> dict:
    """One article's Unit and the final layer's readings of every node of its tree."""
    text, truncated = cut(text, max_cells)
    unit = Unit(text)
    r = colourer.readings(unit, layers=colourer.layers)
    k = max(r.emo)
    root = r.emo[k][0][0]
    return {
        "title": title, "lang": lang, "url": article_url(host, title), "truncated": truncated,
        "depth": r.depth, "cells": list(r.cells),
        "emo": [permille(level) for level in r.emo[k]],     # level L: 5**L nodes x 9 labels
        "summary": summary(root),
    }


def summary(root) -> dict:
    """The whole article's strongest label and its intensity (strongest emotion, not neutral)."""
    values = [float(v) for v in root]
    strongest = max(range(len(values)), key=values.__getitem__)
    return {"emotion": LABELS[strongest], "intensity": round(max(values[:8]), 3)}


def load_index(unit_path: Path) -> list:
    with open(unit_path.with_suffix(".index.jsonl"), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def pick_checkpoint(given: str | None) -> Path:
    if given:
        return Path(given)
    models = paths.models_dir()
    for name in ("emotion_color.pt", "sft.pt", "live.pt"):
        if (models / name).exists():
            return models / name
    raise SystemExit(f"no model in {models}: train one (`unikoodi emotion train`) or pass --checkpoint")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", help="model file (default: models/emotion_color.pt, else sft.pt, live.pt)")
    ap.add_argument("--wiki", action="append", help="digested Wikipedia Unit(s); default unit_library/wikipedia/*.unit")
    ap.add_argument("--titles", help="comma-separated titles for every wiki (default: a set per language)")
    ap.add_argument("--random", type=int, default=10, help="random articles per wiki (default 10)")
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--max-cells", type=int, default=CUBE, help=f"cells per article (default {CUBE}, one cube)")
    ap.add_argument("--min-chars", type=int, default=3000, help="shortest random article, in characters")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args(argv)

    from unikoodi.emotion import UnitColourer             # torch: only when actually exporting
    from unikoodi.emotion.config import EMOTION_COLOURS
    from unikoodi.emotion.config import LABELS as MODEL_LABELS
    if list(MODEL_LABELS) != LABELS:
        raise SystemExit(f"the model's labels changed ({MODEL_LABELS}); update LABELS in this script")

    ckpt = pick_checkpoint(args.checkpoint)
    print(f"model: {ckpt}")
    colourer = UnitColourer(ckpt)
    wikis = [Path(p) for p in args.wiki] if args.wiki else sorted((paths.units_dir() / "wikipedia").glob("*.unit"))
    wikis = [w for w in wikis if w.with_suffix(".index.jsonl").exists()]
    if not wikis:
        raise SystemExit("no digested Wikipedia Units: run `unikoodi corpus wiki simplewiki` (or fiwiki) first")

    from unikoodi.corpus.reading import iter_articles
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.json"):
        old.unlink()
    rng, listed, used = random.Random(args.seed), [], set()
    for wiki in wikis:
        lang, host = wiki_language(wiki)
        titles = [t.strip() for t in args.titles.split(",")] if args.titles else TITLES.get(lang, [])
        index = load_index(wiki)
        wanted = choose(index, titles, args.random, rng, args.min_chars)
        print(f"{wiki.name}: {len(wanted)} articles ({lang})")
        for entry, text in iter_articles(wiki, set(wanted)):
            if len(tokenize(text)) < 50:
                continue
            art = export_article(colourer, entry["title"], text, lang, host, args.max_cells)
            base = f"{lang}-{slug(entry['title'])}"
            aid, i = base, 2
            while aid in used:
                aid, i = f"{base}-{i}", i + 1
            used.add(aid)
            art["id"] = aid
            (out / f"{aid}.json").write_text(json.dumps(art, ensure_ascii=False, separators=(",", ":")),
                                             encoding="utf-8")
            listed.append({"id": aid, "title": art["title"], "lang": lang, "cells": len(art["cells"]),
                           **art["summary"]})
            print(f"  {aid}: {art['summary']['emotion']} {art['summary']['intensity']:.2f}")

    extra = colourer.extra
    index = {
        "exported": datetime.date.today().isoformat(),
        "model": {"checkpoint": ckpt.name, "stage": extra.get("stage"), "step": extra.get("step"),
                  "licence_mode": extra.get("licence_mode"), "commercial_use": extra.get("commercial_use")},
        "labels": LABELS,
        "thresholds": [round(float(t), 3) for t in colourer.thresholds],
        "emotion_colours": {label: list(EMOTION_COLOURS[label]) for label in LABELS},
        "articles": sorted(listed, key=lambda a: (a["lang"], a["title"].lower())),
    }
    (out / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
    size = sum(p.stat().st_size for p in out.glob("*.json"))
    print(f"wrote {len(listed)} articles to {out} ({size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
