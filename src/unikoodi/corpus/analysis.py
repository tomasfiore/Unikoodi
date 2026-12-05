"""Statistics and emotion colours for digested Units."""
from __future__ import annotations

import json
import re
from pathlib import Path

from ..unit import Unit, header_chars
from .reading import iter_articles, iter_chunks
from .text import openings  # noqa: F401  (re-exported for colour_units callers)

MODEL_LANGUAGES = ("en", "fi")  # what the emotion model was trained on


LANGUAGE_CODES = {"English": "en", "Finnish": "fi"}  # Gutenberg names -> codes
MIN_GROUP = 5  # languages with fewer texts are compared with the whole collection


def read_units(paths, model_path: Path, windows: int = 256, threads: int = 0) -> list:
    """The emotion model's raw reading of each Unit, from up to `windows` paragraph openings."""
    import os

    import torch

    from ..emotion.config import NEUTRAL, WINDOW, palette
    from ..emotion.model import load
    torch.set_num_threads(threads or os.cpu_count())
    model, vocab, _, extra = load(model_path)
    model_info = {"file": Path(model_path).name, "stage": extra.get("stage"), "step": extra.get("step")}
    shown = palette(extra.get("licence_mode"))
    readings = []
    for path in paths:
        header = Unit.peek(path)
        texts = openings(Unit.load(path, verify=False).text, windows, WINDOW)
        probs, cols = [], []
        with torch.no_grad():
            for i in range(0, len(texts), 64):
                ids = vocab.batch(texts[i:i + 64], WINDOW)
                e, c = model(ids)
                probs += e.sigmoid().tolist()
                cols += c.softmax(-1).tolist()
        n = max(1, len(probs))
        language = header["extra"].get("language", "")
        readings.append({
            "path": str(path), "title": header["extra"].get("title"), "era": header["extra"].get("era"),
            "language": LANGUAGE_CODES.get(language, language), "windows": len(probs), "model": model_info,
            "emotions": [sum(p[k] for p in probs) / n for k in range(len(probs[0]) if probs else 9)],
            "colours": [sum(c[k] for c in cols) / n for k in range(len(cols[0]) if cols else 11)],
            "intensity": sum(max(p[:NEUTRAL]) for p in probs) / n,
            "palette": shown,
        })
    return readings


def _mean_std(rows: list) -> tuple:
    n = len(rows)
    mean = [sum(r[k] for r in rows) / n for k in range(len(rows[0]))]
    std = [max(0.01, (sum((r[k] - mean[k]) ** 2 for r in rows) / n) ** 0.5) for k in range(len(rows[0]))]
    return mean, std


def relative_colours(readings: list) -> list:
    """Emotion blocks that compare each text with the average of its own language.

    The model's raw readings lean heavily on language (every Finnish text reads alike), so
    the colour reported is the one a text has *more of than its language's average*, and the
    emotion is the one it stands out on most (largest z-score). Intensity is how far it
    stands out (z / 3, capped at 1). The raw reading is kept under "absolute".
    """
    from ..emotion.analyse import _hex, _rgb
    from ..emotion.config import COLOURS, EMOTIONS, LABELS, palette

    groups = {}
    for r in readings:
        groups.setdefault(r["language"], []).append(r)
    everyone = (_mean_std([r["emotions"] for r in readings]), _mean_std([r["colours"] for r in readings]))
    blocks = []
    for r in readings:
        group = groups[r["language"]]
        if len(group) >= MIN_GROUP:
            (e_mean, e_std), (c_mean, c_std) = _mean_std([g["emotions"] for g in group]), \
                _mean_std([g["colours"] for g in group])
            basis = {"group": r["language"], "size": len(group)}
        else:
            (e_mean, e_std), (c_mean, c_std) = everyone
            basis = {"group": "all texts", "size": len(readings)}
        ez = [(r["emotions"][k] - e_mean[k]) / e_std[k] for k in range(len(EMOTIONS))]
        cz = [(r["colours"][k] - c_mean[k]) / c_std[k] for k in range(len(COLOURS))]
        top_e = max(range(len(EMOTIONS)), key=lambda k: ez[k])
        top_c = max(range(len(COLOURS)), key=lambda k: cz[k])
        intensity = min(1.0, max(0.0, ez[top_e] / 3))
        raw_top_c = max(range(len(COLOURS)), key=lambda k: r["colours"][k])
        shown = r.get("palette") or palette("research")
        blocks.append({
            "method": f"relative to {basis['size']} texts ({basis['group']})",
            "colour": _hex(_rgb(shown[top_c][1]), intensity),
            "colour_name": shown[top_c][0], "intensity": round(intensity, 4),
            "top_emotion": EMOTIONS[top_e],
            "distinctive": {EMOTIONS[k]: round(ez[k], 2)
                            for k in sorted(range(len(EMOTIONS)), key=lambda k: -ez[k])[:3]},
            "absolute": {
                "colour": _hex(_rgb(shown[raw_top_c][1]), r["intensity"]),
                "colour_name": shown[raw_top_c][0], "intensity": round(r["intensity"], 4),
                "top_emotion": EMOTIONS[max(range(len(EMOTIONS)), key=lambda k: r["emotions"][k])],
                "emotions": {LABELS[k]: round(v, 4) for k, v in enumerate(r["emotions"])},
            },
            "windows": r["windows"], "model": r["model"],
            "reliable": r["language"] in MODEL_LANGUAGES,
            "note": None if r["language"] in MODEL_LANGUAGES else "language outside the model's training data",
        })
    return blocks


def colour_units(paths, model_path: Path, windows: int = 256, threads: int = 0) -> list:
    """Read each Unit with the emotion model and write its emotion colour into the .unit header.

    The colour is relative to the other texts in the same language (see relative_colours);
    the header's "emotion" block also keeps the raw reading, the model used, and whether the
    text's language is one the model was trained on.
    """
    readings = read_units(paths, model_path, windows, threads)
    results = []
    for r, block in zip(readings, relative_colours(readings)):
        block = {k: v for k, v in block.items() if v is not None}
        Unit.annotate(r["path"], emotion=block)
        results.append({"path": r["path"], "title": r["title"], "language": r["language"], "era": r["era"],
                        **block})
    return results


def render_colours(results: list) -> str:
    lines = [f"{'colour':<10} {'name':<7} {'int':>4}  {'stands out on':<14} {'lang':<4} {'era':<13} title"]
    for r in sorted(results, key=lambda r: (not r["reliable"], r["language"], r["colour_name"])):
        flag = "" if r["reliable"] else "  (outside model languages)"
        title = (r["title"] or "").replace("\n", " ")[:45]
        lines.append(f"{r['colour']:<10} {r['colour_name']:<7} {r['intensity']:>4.2f}  {r['top_emotion']:<14} "
                     f"{r['language']:<4} {(r['era'] or ''):<13} {title}{flag}")
    return "\n".join(lines)


_WORD = re.compile(r"[^\W\d_]+(?:[-'’][^\W\d_]+)*")


def corpus_stats(unit_path: Path, top: int = 30) -> dict:
    """Size, article lengths, letters, words and branch layout of a digested Unit."""
    from collections import Counter
    unit_path = Path(unit_path)
    header = Unit.peek(unit_path)
    depth, cells = header["depth"], header["length"]
    BRANCH_SIZE = 5 ** (depth - 1)
    entries = [json.loads(line) for line in open(unit_path.with_suffix(".index.jsonl"), encoding="utf-8")]
    lengths = sorted(e["length"] for e in entries)
    pct = lambda p: lengths[min(len(lengths) - 1, int(p * len(lengths)))]  # noqa: E731

    letters, words, total = Counter(), Counter(), 0
    for chunk in iter_chunks(unit_path):
        letters.update(chunk)
        words.update(w.lower() for w in _WORD.findall(chunk))
        total += len(chunk)
    alpha = sum(n for c, n in letters.items() if c.isalpha())
    latin = sum(n for c, n in letters.items() if c.isalpha() and ord(c) < 0x250)
    folded = Counter()  # letters with case folded together
    for c, n in letters.items():
        if c.isalpha():
            folded[c.lower()] += n

    branches = []
    for b in range(5):
        lo, hi = b * BRANCH_SIZE, (b + 1) * BRANCH_SIZE
        inside = [e for e in entries if lo <= e.get("cell", e["start"]) < hi]
        branches.append({"branch": b, "cells": max(0, min(cells, hi) - lo), "articles": len(inside),
                         "first": inside[0]["title"] if inside else None,
                         "last": inside[-1]["title"] if inside else None})
    return {
        "unit": unit_path.name, "source": header["extra"].get("source"), "articles": len(entries),
        "characters": header_chars(header), "cells": cells, "depth": depth, "capacity": 5 ** depth,
        "fill": cells / 5 ** depth, "branch_size": BRANCH_SIZE,
        "article_length": {"median": pct(0.5), "mean": sum(lengths) / len(lengths), "p10": pct(0.1),
                           "p90": pct(0.9), "max": lengths[-1]},
        "longest": [(e["title"], e["length"]) for e in sorted(entries, key=lambda e: -e["length"])[:10]],
        "distinct_characters": len(letters), "letters_share": alpha / total,
        "latin_share_of_letters": latin / max(1, alpha),
        "finnish_letters_per_1000": {c: 1000 * folded[c] / max(1, alpha) for c in "äöå"},
        "top_letters": [(c, n / max(1, alpha)) for c, n in folded.most_common(top)],
        "words": sum(words.values()), "distinct_words": len(words),
        "top_words": words.most_common(top),
        "branches": branches,
    }


def corpus_emotions(unit_path: Path, model_path: Path, sample: int = 3000, seed: int = 0,
                    batch: int = 64, threads: int = 2) -> dict:
    """Emotion and colour of a random sample of article openings (first 125 body characters).

    The model reads one 125-character window, so each article is judged by how it opens;
    articles are also grouped by the Unit's five top-level branches.
    """
    import random

    import torch

    from ..emotion.config import COLOURS, EMOTIONS, LABELS, WINDOW, palette
    from ..emotion.model import load
    torch.set_num_threads(threads)
    model, vocab, thresholds, extra = load(model_path)
    shown = palette(extra.get("licence_mode"))
    unit_path = Path(unit_path)
    header = Unit.peek(unit_path)
    branch_size = 5 ** (header["depth"] - 1)
    count = sum(1 for _ in open(unit_path.with_suffix(".index.jsonl"), encoding="utf-8"))
    rng = random.Random(seed)
    wanted = set(rng.sample(range(count), min(sample, count)))

    rows = []
    for entry, text in iter_articles(unit_path, wanted):
        title, _, body = text.partition("\n\n")
        rows.append((entry, body.replace("\n", " ")[:WINDOW]))

    probs, cols = [], []
    with torch.no_grad():
        for i in range(0, len(rows), batch):
            ids = vocab.batch([t for _, t in rows[i:i + batch]], WINDOW)
            e, c = model(ids)
            probs += e.sigmoid().tolist()
            cols += c.softmax(-1).tolist()

    n = len(rows)
    mean = [sum(p[k] for p in probs) / n for k in range(len(LABELS))]
    detected = [sum(p[k] >= thresholds[k] for p in probs) / n for k in range(len(LABELS))]
    dominant = [0] * len(EMOTIONS)
    colour_counts = [0] * len(COLOURS)
    for p, c in zip(probs, cols):
        dominant[max(range(len(EMOTIONS)), key=lambda k: p[k])] += 1
        colour_counts[max(range(len(COLOURS)), key=lambda k: c[k])] += 1

    def describe(idx):
        p, c = probs[idx], cols[idx]
        k = max(range(len(COLOURS)), key=lambda j: c[j])
        return {"title": rows[idx][0]["title"], "opening": rows[idx][1][:90],
                "colour": shown[k][1], "colour_name": shown[k][0],
                "intensity": round(max(p[:len(EMOTIONS)]), 3)}

    strongest = {LABELS[k]: [describe(i) for i in sorted(range(n), key=lambda i: -probs[i][k])[:5]]
                 for k in range(len(EMOTIONS))}
    branches = []
    for b in range(5):
        members = [i for i in range(n) if rows[i][0].get("cell", rows[i][0]["start"]) // branch_size == b]
        if not members:
            branches.append({"branch": b, "articles": 0})
            continue
        bc = [sum(cols[i][k] for i in members) / len(members) for k in range(len(COLOURS))]
        be = [sum(probs[i][k] for i in members) / len(members) for k in range(len(EMOTIONS))]
        top_c = max(range(len(COLOURS)), key=lambda k: bc[k])
        branches.append({"branch": b, "articles": len(members), "colour_name": shown[top_c][0],
                         "colour": shown[top_c][1],
                         "top_emotion": EMOTIONS[max(range(len(EMOTIONS)), key=lambda k: be[k])]})
    return {
        "unit": unit_path.name, "model": Path(model_path).name, "model_stage": extra.get("stage"),
        "sample": n, "mean": dict(zip(LABELS, mean)), "detected_share": dict(zip(LABELS, detected)),
        "dominant_share": {EMOTIONS[k]: dominant[k] / n for k in range(len(EMOTIONS))},
        "colour_share": {shown[k][0]: colour_counts[k] / n for k in range(len(COLOURS))},
        "strongest": strongest, "branches": branches,
    }


def render_stats(s: dict) -> str:
    al = s["article_length"]
    lines = [
        f"{s['unit']}: {s['articles']:,} articles, {s['characters']:,} characters, {s['cells']:,} word cells",
        f"Unit depth {s['depth']} ({s['capacity']:,} cells, {s['fill']:.1%} filled); "
        f"each top-level branch holds {s['branch_size']:,} cells",
        f"article length: median {al['median']:,}, mean {al['mean']:,.0f}, 10–90% {al['p10']:,}–{al['p90']:,}, "
        f"longest {al['max']:,}",
        "longest: " + ", ".join(f"{t} ({n:,})" for t, n in s["longest"][:5]),
        f"{s['distinct_characters']:,} distinct characters; letters are {s['letters_share']:.1%} of the text, "
        f"{s['latin_share_of_letters']:.2%} of letters Latin",
        "per 1000 letters: " + ", ".join(f"{c} {v:.1f}" for c, v in s["finnish_letters_per_1000"].items()),
        "commonest letters: " + " ".join(f"{c} {v:.1%}" for c, v in s["top_letters"][:12]),
        f"{s['words']:,} words, {s['distinct_words']:,} distinct",
        "commonest words: " + ", ".join(w for w, _ in s["top_words"][:25]),
        "branches:",
    ]
    for b in s["branches"]:
        lines.append(f"  {b['branch']}: {b['cells']:>12,} cells  {b['articles']:>8,} articles  "
                     f"{b['first'] or '-'} … {b['last'] or '-'}")
    return "\n".join(lines)


def render_emotions(r: dict) -> str:
    pct = lambda d: ", ".join(f"{k} {v:.0%}" for k, v in sorted(d.items(), key=lambda kv: -kv[1]))  # noqa: E731
    lines = [
        f"{r['unit']}: {r['sample']:,} article openings read by {r['model']} (stage {r['model_stage']})",
        "strongest emotion per article: " + pct(r["dominant_share"]),
        "detected (over threshold):     " + pct({k: v for k, v in r["detected_share"].items()}),
        "dominant colour:               " + pct({k: v for k, v in r["colour_share"].items() if v > 0}),
        "most strongly …",
    ]
    for emotion, rows in r["strongest"].items():
        lines.append(f"  {emotion:<12} " + " | ".join(f"{x['title']} ({x['colour_name']})" for x in rows[:3]))
    lines.append("top-level branches:")
    for b in r["branches"]:
        if b["articles"]:
            lines.append(f"  {b['branch']}: {b['articles']:>5} sampled  {b['colour']} {b['colour_name']:<7} "
                         f"mostly {b['top_emotion']}")
    return "\n".join(lines)
