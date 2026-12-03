"""Datasets: emotion-labelled sentences, the NRC colour lexicon and the books corpus."""
from __future__ import annotations

import hashlib
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from .config import (
    COLOUR_NAMES,
    COLOURS,
    DAIR_NAMES,
    DAIR_TO_PLUTCHIK,
    EMOTIONS,
    GO_NAMES,
    GO_TO_PLUTCHIK,
    LABELS,
    LIB,
    LICENCE_SOURCES,
)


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


BRIGHTER_EMOTIONS = ("anger", "fear", "joy", "sadness", "surprise")  # English: disgust not annotated


def load_brighter() -> list:
    """BRIGHTER (SemEval-2025 Task 11) English: multi-label anger, fear, joy, sadness, surprise.

    Rows are (text, y, src, mask): the mask marks the labels BRIGHTER annotates, so disgust,
    trust, anticipation and neutral (a text without the five may still show trust) are left
    out of the loss and the metrics instead of being taught as absent.
    """
    mask = labels_vector(BRIGHTER_EMOTIONS)
    out = []
    for split in ("train", "dev", "test"):
        for r in _parquet(LIB / "emotion" / "brighter" / "eng" / f"{split}.parquet"):
            text = (r["text"] or "").strip()
            if len(text) >= 2:
                out.append((text, labels_vector([e for e in BRIGHTER_EMOTIONS if r[e]]), "brighter-en", mask))
    return out


def load_dair(split: str) -> list:
    path = LIB / "emotion" / "dair_emotion" / f"{split}-00000-of-00001.parquet"
    return [(r["text"], labels_vector(DAIR_TO_PLUTCHIK[DAIR_NAMES[r["label"]]]), "dair")
            for r in _parquet(path)]


EMOLEX = LIB / "emotion" / "nrc" / "NRC-Emotion-Lexicon.zip"
_WORD = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?")


class ColourLexicon:
    """NRC Word-Colour Association Lexicon: word -> distribution over the 11 colours."""

    def __init__(self, path: Path = LIB / "emotion" / "nrc" / "NRC-Colour-Lexicon-v0.92.zip",
                 finnish: bool | Path = True):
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
        self.stems = {}
        if finnish:
            self._add_finnish(finnish if isinstance(finnish, Path) else EMOLEX)

    def _add_finnish(self, emolex: Path):
        """Finnish words take the colours of the English words NRC translated them from.

        Finnish inflects heavily (sota, sodan, sodassa), so besides exact words a stem (the
        word without its last letter, for words of 5+ letters) is matched by prefix.
        """
        if not emolex.exists():
            return
        with zipfile.ZipFile(emolex) as z:
            name = next((n for n in z.namelist() if n.endswith("Finnish-NRC-EmoLex.txt")), None)
            if not name:
                return
            for line in z.read(name).decode("utf-8", "replace").splitlines()[1:]:
                cols = line.split("\t")
                english, finnish = cols[0].strip().lower(), cols[-1].strip().lower()
                dist = self.words.get(english)
                if not dist or not finnish or " " in finnish or finnish == english:
                    continue
                self.words.setdefault(finnish, dist)
                if len(finnish) >= 5:
                    self.stems.setdefault(finnish[:-1], dist)

    def _lookup(self, word: str):
        dist = self.words.get(word)
        if dist or not self.stems:
            return dist
        for cut in range(len(word) - 1, 3, -1):  # longest known stem that starts the word
            dist = self.stems.get(word[:cut])
            if dist:
                return dist
        return None

    def target(self, text: str):
        """Colour distribution for a text from its words, or None if no word has a colour."""
        acc = [0.0] * len(COLOURS)
        for w in _WORD.findall(text.lower()):
            dist = self._lookup(w)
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


def load_books(public_domain_only: bool = False) -> list:
    """Book bodies for language pretraining; optionally without COPYRIGHTED Gutenberg eBooks."""
    from ..licences import COPYRIGHTED_EBOOK
    out = []
    for p in sorted((LIB / "books").glob("*.txt")):
        raw = p.read_text(encoding="utf-8", errors="replace")
        if public_domain_only and COPYRIGHTED_EBOOK.search(raw[:5000]):
            continue
        out.append(gutenberg_body(raw))
    return out


def neutral_prose(per_source: int, seed: int = 0, public_domain_only: bool = False) -> list:
    """Encyclopedia and book openings labelled neutral: the model's counterweight to the
    emotional dialogue (subtitles, comments, tweets) the labelled datasets consist of.

    Reads digested Units from unit_library/ (Simple English and Finnish Wikipedia, the
    English and Finnish books); missing ones are skipped. Each item is one paragraph
    opening of at most one window (125 characters).
    """
    import random

    from .. import paths
    from ..corpus.reading import iter_articles
    from ..corpus.text import openings
    from .config import WINDOW

    rng = random.Random(seed)
    rows = []
    units = paths.units_dir()
    for name, lang in (("simplewiki", "en"), ("fiwiki", "fi")):
        unit = units / "wikipedia" / f"{name}.unit"
        if not unit.exists():
            continue
        count = sum(1 for _ in open(unit.with_suffix(".index.jsonl"), encoding="utf-8"))
        wanted = set(rng.sample(range(count), min(per_source, count)))
        for _, text in iter_articles(unit, wanted):
            body = text.partition("\n\n")[2]
            first = openings(body, 1, WINDOW)
            if first:
                rows.append((first[0], labels_vector(["neutral"]), f"wiki-{lang}"))
    from ..unit import Unit
    books = [p for p in sorted((units / "books").glob("*.unit"))
             if not public_domain_only or Unit.peek(p)["extra"].get("copyright") == "public domain"]
    per_book = max(1, per_source // 4 // max(1, len(books)))
    for path in books:
        lang = "fi" if path.stem.endswith("_fi") else "en"
        for t in openings(Unit.load(path, verify=False).text, per_book * 8, WINDOW)[::8]:
            rows.append((t, labels_vector(["neutral"]), f"books-{lang}"))
    return rows


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-ZÅÄÖ])")


def sentences(text: str, low: int = 15, high: int = 125) -> list:
    """Whole sentences of `low`..`high` characters, one paragraph line at a time."""
    out = []
    for para in text.split("\n"):
        for s in _SENTENCE_END.split(para.strip()):
            s = s.strip()
            if low <= len(s) <= high and s[-1] in ".!?" and not s.startswith(("*", "|", "{")):
                out.append(s)
    return out


def neutral_sentences(per_source: int, seed: int = 1) -> list:
    """Single short encyclopedia sentences labelled neutral, from Simple English and Finnish
    Wikipedia.

    Paragraph openings (neutral_prose) are full 125-character windows, while the emotional
    examples are short subtitle and comment lines, so a model trained on openings alone learns
    "short = emotional": it called 32% of short Finnish Wikipedia sentences emotional. These
    short neutral sentences break that shortcut. One random sentence per sampled article.
    """
    import random

    from .. import paths
    from ..corpus.reading import iter_articles

    rng = random.Random(seed)
    rows = []
    for name, lang in (("simplewiki", "en"), ("fiwiki", "fi")):
        unit = paths.units_dir() / "wikipedia" / f"{name}.unit"
        if not unit.exists():
            continue
        count = sum(1 for _ in open(unit.with_suffix(".index.jsonl"), encoding="utf-8"))
        wanted = set(rng.sample(range(count), min(per_source * 2, count)))
        found = 0
        for _, text in iter_articles(unit, wanted):
            options = sentences(text.partition("\n\n")[2])
            if options:
                rows.append((rng.choice(options), labels_vector(["neutral"]), f"wikisent-{lang}"))
                found += 1
                if found >= per_source:
                    break
    return rows


def balance_languages(train: list, cap: int = 5) -> list:
    """Repeat Finnish training items so Finnish roughly matches English in size and in the
    share of each emotion.

    Each Finnish item is repeated by the language ratio (at most 3), more when it carries an
    emotion Finnish has less of than English (joy, trust, ...), up to `cap` copies.
    """
    fi = [it for it in train if it["lang"] == "fi"]
    en = [it for it in train if it["lang"] != "fi"]
    if not fi or len(en) <= len(fi):
        return train

    def shares(items):
        n = len(items)
        return [sum(it["y"][k] for it in items) / n for k in range(len(LABELS))]

    base = min(3, len(en) / len(fi))
    en_share, fi_share = shares(en), shares(fi)
    out = list(train)
    for it in fi:
        boost = max([en_share[k] / fi_share[k] for k, on in enumerate(it["y"])
                     if on and fi_share[k] > 0] or [1.0])
        copies = min(cap, round(base * max(1.0, boost)))
        out += [it] * (copies - 1)
    return out


def emotion_colour_target(y: list) -> list:
    """Colour distribution from emotion labels via EMOTION_SLOTS (no lexicon needed)."""
    from .config import EMOTION_SLOTS
    acc = [0.0] * len(COLOURS)
    for k, on in enumerate(y):
        if on:
            acc[COLOUR_NAMES.index(EMOTION_SLOTS[LABELS[k]])] += 1.0
    s = sum(acc)
    return [a / s for a in acc] if s else None


def language_of(src: str) -> str:
    return "fi" if src.endswith("-fi") or src.endswith("_fi") else "en"


def build_datasets(lex: ColourLexicon | None, limit: int | None = None, neutral_per_source: int = 0,
                   balance: bool = False, licence: str = "research", neutral_sentences_per_source: int = 0):
    """Train and validation items: {"text", "y" (9 labels), "src", "lang", "col" (11 colours or None),
    "m" (9 label weights: 0 for labels the source does not annotate)}.

    lex:                word-colour lexicon for colour targets; None = colours from the emotion
                        labels (EMOTION_SLOTS), as "commercial" training does.
    licence:            "commercial" leaves out non-commercial sources (dair-ai/emotion) and
                        copyrighted books; "research" uses everything.
    neutral_per_source: add that many neutral prose openings per Wikipedia (see neutral_prose).
    neutral_sentences_per_source: add that many short neutral Wikipedia sentences per language
                        (see neutral_sentences).
    balance:            repeat Finnish training items until they roughly match English in size and
                        emotion mix (see balance_languages).
    limit:            keep an evenly spread subset of each split, for quick test runs.
    """
    train, val = [], []

    every = [1.0] * len(LABELS)

    def add(rows, dest=None):
        for text, y, src, *mask in rows:
            item = {"text": text, "y": y, "src": src, "lang": language_of(src), "m": mask[0] if mask else every}
            (dest if dest is not None else (val if held_out(text) else train)).append(item)

    add(load_xed())
    if "brighter" in LICENCE_SOURCES[licence]:
        add(load_brighter())
    add(load_goemotions("train"), train)
    add(load_goemotions("validation"), val)
    if licence == "research":
        add(load_dair("train"), train)
        add(load_dair("validation"), val)
    if neutral_per_source:
        add(neutral_prose(neutral_per_source, public_domain_only=licence == "commercial"))
    if neutral_sentences_per_source:
        add(neutral_sentences(neutral_sentences_per_source))
    if limit:
        train = train[::max(1, len(train) // limit)][:limit]
        val = val[::max(1, len(val) // max(1, limit // 5))][:max(1, limit // 5)]
    for item in train + val:  # after the limit: colour targets only for what is kept
        item["col"] = lex.target(item["text"]) if lex else emotion_colour_target(item["y"])
    if balance:
        train = balance_languages(train)
    return train, val
