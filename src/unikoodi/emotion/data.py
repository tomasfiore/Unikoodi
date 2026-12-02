"""Datasets: emotion-labelled sentences, the NRC colour lexicon and the books corpus."""
from __future__ import annotations

import hashlib
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from .config import COLOUR_NAMES, COLOURS, DAIR_NAMES, DAIR_TO_PLUTCHIK, EMOTIONS, GO_NAMES, GO_TO_PLUTCHIK, LABELS, LIB


def labels_vector(names) -> list:
    y = [0.0] * len(LABELS)
    for n in names:
        y[LABELS.index(n)] = 1.0
    return y


def held_out(text: str) -> bool:
    """Stable 10% validation split for datasets that ship without one."""
    return int(hashlib.md5(text.encode("utf-8")).hexdigest(), 16) % 10 == 0


def load_xed() -> list:
    """XED subtitles (Plutchik labels 1-8, neutral files separate), English and Finnish."""
    out = []
    base = LIB / "emotion" / "xed"
    for lang in ("en", "fi"):
        for line in (base / f"{lang}-annotated.tsv").read_text(encoding="utf-8").splitlines():
            if "\t" not in line:
                continue
            text, labs = line.rsplit("\t", 1)  # format: sentence<TAB>1, 4, 7
            ids = [int(x) for x in re.findall(r"\d+", labs)]
            names = [EMOTIONS[i - 1] for i in ids if 1 <= i <= 8] or ["neutral"]
            out.append((text.strip(), labels_vector(names), f"xed-{lang}"))
        neu = base / f"neu_{lang}.txt"
        if neu.exists():
            for line in neu.read_text(encoding="utf-8").splitlines():
                text = line.split("\t", 1)[-1].strip()  # format: label<TAB>sentence
                if text:
                    out.append((text, labels_vector(["neutral"]), f"xed-{lang}"))
    return [r for r in out if len(r[0]) >= 2]


def _parquet(path: Path) -> list:
    import pyarrow.parquet as pq
    return pq.read_table(path).to_pylist()


def load_goemotions(split: str) -> list:
    path = LIB / "emotion" / "go_emotions" / "simplified" / f"{split}-00000-of-00001.parquet"
    out = []
    for r in _parquet(path):
        names = {p for label in r["labels"] for p in GO_TO_PLUTCHIK[GO_NAMES[label]]}
        if len(names) > 1:
            names.discard("neutral")
        out.append((r["text"], labels_vector(names), "goemotions"))
    return out


def load_dair(split: str) -> list:
    path = LIB / "emotion" / "dair_emotion" / f"{split}-00000-of-00001.parquet"
    return [(r["text"], labels_vector(DAIR_TO_PLUTCHIK[DAIR_NAMES[r["label"]]]), "dair")
            for r in _parquet(path)]


class ColourLexicon:
    """NRC Word-Colour Association Lexicon: word -> distribution over the 11 colours."""

    def __init__(self, path: Path = LIB / "emotion" / "nrc" / "NRC-Colour-Lexicon-v0.92.zip"):
        votes = defaultdict(lambda: [0.0] * len(COLOURS))
        senses = Counter()
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                if name.startswith("__MACOSX") or not name.endswith("senselevel-v0.92.txt"):
                    continue
                for line in z.read(name).decode("utf-8", "replace").splitlines():
                    colour = re.search(r"Colou?r=(\w+)", line)
                    if not colour:
                        continue
                    word = line.split("\t")[0].split("--")[0].strip().lower()
                    c = colour.group(1).lower().replace("gray", "grey")
                    senses[word] += 1
                    if c in COLOURS:
                        share = 1.0
                        v = re.search(r"VotesForThisColou?r=(\d+)", line)
                        t = re.search(r"TotalVotesCast=(\d+)", line)
                        if v and t and int(t.group(1)) > 0:
                            share = int(v.group(1)) / int(t.group(1))
                        votes[word][COLOUR_NAMES.index(c)] += share
        if not senses:
            raise ValueError(f"no colour entries found in {path}")
        # Average over a word's senses; a sense voted "None" dilutes the association.
        self.words = {w: [x / senses[w] for x in v] for w, v in votes.items() if sum(v) > 0}

    def target(self, text: str):
        """Colour distribution for a text from its words, or None if no word has a colour."""
        acc = [0.0] * len(COLOURS)
        for w in re.findall(r"[a-z']+", text.lower()):
            dist = self.words.get(w)
            if dist:
                acc = [a + d for a, d in zip(acc, dist)]
        s = sum(acc)
        return [a / s for a in acc] if s > 0 else None


def gutenberg_body(text: str) -> str:
    """Book text without Project Gutenberg's header and licence, whitespace collapsed."""
    start = re.search(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG[^\n]*", text)
    end = re.search(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG", text)
    body = text[start.end() if start else 0:end.start() if end else len(text)]
    return re.sub(r"\s+", " ", body).strip()


def load_books() -> list:
    return [gutenberg_body(p.read_text(encoding="utf-8", errors="replace"))
            for p in sorted((LIB / "books").glob("*.txt"))]


def build_datasets(lex: ColourLexicon, limit: int | None = None):
    """Train and validation items: {"text", "y" (9 labels), "src", "col" (11 colours or None)}.

    `limit` keeps an evenly spread subset of each split, for quick test runs.
    """
    train, val = [], []

    def add(rows, dest=None):
        for text, y, src in rows:
            item = {"text": text, "y": y, "src": src}
            (dest if dest is not None else (val if held_out(text) else train)).append(item)

    add(load_xed())
    add(load_goemotions("train"), train)
    add(load_goemotions("validation"), val)
    add(load_dair("train"), train)
    add(load_dair("validation"), val)
    if limit:
        train = train[::max(1, len(train) // limit)][:limit]
        val = val[::max(1, len(val) // max(1, limit // 5))][:max(1, limit // 5)]
    for item in train + val:  # after the limit: colour targets only for what is kept
        item["col"] = lex.target(item["text"])
    return train, val
