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


BRIGHTER_EMOTIONS = ("anger", "disgust", "fear", "joy", "sadness", "surprise")


def load_brighter(languages=None) -> list:
    """BRIGHTER (SemEval-2025 Task 11): multi-label anger, disgust, fear, joy, sadness, surprise in
    up to 28 languages (library/emotion/brighter/<language>/).

    Rows are (text, y, src, mask), src "brighter-<language>" ("brighter-en" for English). The mask
    marks the labels a row is annotated for: a language that leaves one out (English has no
    disgust) has no value there, and trust, anticipation and neutral are never annotated (a text
    without the six may still show trust), so they are left out of the loss and the metrics.
    """
    base = LIB / "emotion" / "brighter"
    out = []
    for folder in sorted(p for p in base.iterdir() if p.is_dir()):
        language = folder.name
        if languages and language not in languages:
            continue
        src = "brighter-en" if language == "eng" else f"brighter-{language}"
        for split in sorted(folder.glob("*.parquet")):
            for r in _parquet(split):
                text = (r["text"] or "").strip()
                if len(text) < 2:
                    continue
                known = [e for e in BRIGHTER_EMOTIONS if r.get(e) is not None]
                if not known:
                    continue
                out.append((text, labels_vector([e for e in known if r[e]]), src, labels_vector(known)))
    return out


# --- research-only text sets (scripts/download_emotion_data.py) -------------------------------

def _mask_except(*unknown) -> list:
    return [0.0 if label in unknown else 1.0 for label in LABELS]


def load_tweet_eval() -> tuple:
    """TweetEval emotion: one of anger, joy, optimism (anticipation and joy), sadness per tweet."""
    base = LIB / "emotion" / "tweet_eval"
    names = [["anger"], ["joy"], ["anticipation", "joy"], ["sadness"]]
    mask = labels_vector(["anger", "joy", "anticipation", "sadness"])
    split = {}
    for name in ("train", "validation", "test"):
        path = base / f"{name}.parquet"
        split[name] = [(r["text"], labels_vector(names[r["label"]]), "tweet-eval", mask)
                       for r in _parquet(path)] if path.exists() else []
    return split["train"], split["validation"] + split["test"]


EMPATHETIC_TO_PLUTCHIK = {
    "afraid": ["fear"], "angry": ["anger"], "annoyed": ["anger"], "anticipating": ["anticipation"],
    "anxious": ["fear"], "apprehensive": ["fear"], "ashamed": ["sadness"], "caring": ["trust"],
    "confident": ["trust"], "content": ["joy"], "devastated": ["sadness"], "disappointed": ["sadness"],
    "disgusted": ["disgust"], "embarrassed": ["sadness"], "excited": ["joy", "anticipation"],
    "faithful": ["trust"], "furious": ["anger"], "grateful": ["joy", "trust"], "guilty": ["sadness"],
    "hopeful": ["anticipation"], "impressed": ["surprise"], "jealous": ["anger"], "joyful": ["joy"],
    "lonely": ["sadness"], "nostalgic": ["sadness"], "prepared": ["anticipation"], "proud": ["joy"],
    "sad": ["sadness"], "sentimental": ["sadness"], "surprised": ["surprise"], "terrified": ["fear"],
    "trusting": ["trust"],
}


def load_empathetic() -> tuple:
    """EmpatheticDialogues: the situation each conversation was written about, labelled with the
    emotion it was written for (32 mapped onto Plutchik's 8; neutral is not annotated)."""
    import csv
    base = LIB / "emotion" / "empathetic_dialogues" / "empatheticdialogues"
    mask = _mask_except("neutral")
    split = {}
    for name in ("train", "valid", "test"):
        rows, seen = [], set()
        path = base / f"{name}.csv"
        if path.exists():
            with open(path, encoding="utf-8", newline="") as f:
                for r in csv.DictReader(f):
                    if r["conv_id"] in seen or r["context"] not in EMPATHETIC_TO_PLUTCHIK:
                        continue
                    seen.add(r["conv_id"])
                    text = r["prompt"].replace("_comma_", ",").strip()
                    if len(text) >= 2:
                        rows.append((text, labels_vector(EMPATHETIC_TO_PLUTCHIK[r["context"]]),
                                     "empathetic-dialogues", mask))
        split[name] = rows
    return split["train"], split["valid"] + split["test"]


DIALOGUE_LABELS = {"0": "neutral", "1": "anger", "2": "disgust", "3": "fear", "4": "joy", "5": "sadness",
                   "6": "surprise"}


def load_daily_dialog(neutral_share: float = 0.25) -> tuple:
    """DailyDialog: every utterance with its emotion (none = neutral; no anticipation or trust).
    Most lines are neutral, so only `neutral_share` of those are kept (always the same ones)."""
    base = LIB / "emotion" / "daily_dialog"
    mask = _mask_except("anticipation", "trust")
    split = {}
    for name in ("train", "validation", "test"):
        rows = []
        texts = base / name / name / f"dialogues_{name}.txt"
        labels = base / name / name / f"dialogues_emotion_{name}.txt"
        if texts.exists():
            for line, tags in zip(texts.read_text(encoding="utf-8").splitlines(),
                                  labels.read_text(encoding="utf-8").splitlines()):
                for text, tag in zip(line.split("__eou__"), tags.split()):
                    text = re.sub(r"\s+([,.!?;:'])", r"\1", text.strip()).replace(" ' ", "'")
                    label = DIALOGUE_LABELS.get(tag)
                    if len(text) < 2 or label is None:
                        continue
                    keep = int(hashlib.md5(text.encode()).hexdigest(), 16) % 100 < neutral_share * 100
                    if label == "neutral" and not keep:
                        continue
                    rows.append((text, labels_vector([label]), "daily-dialog", mask))
        split[name] = rows
    return split["train"], split["validation"] + split["test"]


def load_meld() -> tuple:
    """MELD: lines of dialogue from the TV series Friends with their emotion (text only)."""
    import csv
    base = LIB / "emotion" / "meld"
    mask = _mask_except("anticipation", "trust")
    split = {}
    for name in ("train", "dev", "test"):
        rows = []
        path = base / f"{name}_sent_emo.csv"
        if path.exists():
            with open(path, encoding="utf-8", newline="") as f:
                for r in csv.DictReader(f):
                    text = r["Utterance"].strip()
                    label = r["Emotion"].strip().lower()
                    if len(text) >= 2 and label in LABELS:
                        rows.append((text, labels_vector([label]), "meld", mask))
        split[name] = rows
    return split["train"], split["dev"] + split["test"]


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


def load_books(public_domain_only: bool = False, world: bool = True) -> list:
    """Book bodies for language pretraining: library/books/*.txt and, with `world`, the
    multilingual library/books/world/<language>/*.txt (58 languages).

    public_domain_only leaves out COPYRIGHTED Gutenberg eBooks, and world books whose digested
    Unit (unit_library/books/world/) does not say "public domain" (life + 70 years).
    """
    from .. import paths
    from ..licences import COPYRIGHTED_EBOOK
    from ..unit import Unit
    files = sorted((LIB / "books").glob("*.txt"))
    if world:
        files += sorted((LIB / "books" / "world").glob("*/*.txt"))
    out = []
    for p in files:
        if public_domain_only and p.parent.parent.name == "world":
            unit = paths.units_dir() / "books" / "world" / p.parent.name / f"{p.stem}.unit"
            if not unit.exists() or Unit.peek(unit)["extra"].get("copyright") != "public domain":
                continue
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


VAL_PER_SOURCE = 3000   # validation items kept per source, so evaluating stays quick


def build_datasets(lex: ColourLexicon | None, limit: int | None = None, neutral_per_source: int = 0,
                   balance: bool = False, licence: str = "research", neutral_sentences_per_source: int = 0,
                   pictures: bool = False):
    """Train and validation items: {"text" or "face", "y" (9 labels), "src", "lang", "col" (11 colours
    or None), "m" (9 label weights: 0 for labels the source does not annotate)}.

    lex:                word-colour lexicon for colour targets; None = colours from the emotion
                        labels (EMOTION_SLOTS), as "commercial" training does.
    licence:            which sources may be used (LICENCE_SOURCES): "commercial" only commercially
                        usable ones; "research" everything downloaded.
    pictures:           add the face datasets the licence allows ("face": 48 x 48 grey uint8).
    neutral_per_source: add that many neutral prose openings per Wikipedia (see neutral_prose).
    neutral_sentences_per_source: add that many short neutral Wikipedia sentences per language
                        (see neutral_sentences).
    balance:            repeat Finnish training items until they roughly match English in size and
                        emotion mix (see balance_languages).
    limit:              keep an evenly spread subset of each split, for quick test runs.
    """
    from .faces import load_faces
    sources = set(LICENCE_SOURCES[licence])
    train, val = [], []
    every = [1.0] * len(LABELS)

    def add(rows, dest=None):
        for text, y, src, *mask in rows:
            item = {"text": text, "y": y, "src": src, "lang": language_of(src), "m": mask[0] if mask else every}
            (dest if dest is not None else (val if held_out(text) else train)).append(item)

    def add_split(loaded):
        add(loaded[0], train)
        add(loaded[1], val)

    add(load_xed())
    if "brighter" in sources:
        add(load_brighter())
    add(load_goemotions("train"), train)
    add(load_goemotions("validation"), val)
    if "dair-emotion" in sources:
        add(load_dair("train"), train)
        add(load_dair("validation"), val)
    for name, loader in (("tweet-eval", load_tweet_eval), ("empathetic-dialogues", load_empathetic),
                         ("daily-dialog", load_daily_dialog), ("meld", load_meld)):
        if name in sources:
            add_split(loader())
    if neutral_per_source:
        add(neutral_prose(neutral_per_source, public_domain_only=licence == "commercial"))
    if neutral_sentences_per_source:
        add(neutral_sentences(neutral_sentences_per_source))
    if pictures:
        faces_train, faces_val = load_faces(sorted(sources))
        for dest, rows in ((train, faces_train), (val, faces_val)):
            dest += [{"face": face, "y": y, "src": src, "lang": "faces", "m": mask}
                     for face, y, src, mask in rows]
    val = _cap_per_source(val, VAL_PER_SOURCE)
    if limit:
        train = train[::max(1, len(train) // limit)][:limit]
        val = val[::max(1, len(val) // max(1, limit // 5))][:max(1, limit // 5)]
    for item in train + val:  # after the limit: colour targets only for what is kept
        if "face" in item:
            item["col"] = None if lex else emotion_colour_target(item["y"])
        else:
            item["col"] = lex.target(item["text"]) if lex else emotion_colour_target(item["y"])
    if balance:
        train = balance_languages(train)
    return train, val


def _cap_per_source(items: list, cap: int) -> list:
    """At most `cap` items per source, evenly spread, in their order."""
    by_source = defaultdict(list)
    for item in items:
        by_source[item["src"]].append(item)
    keep = {id(item) for rows in by_source.values() for item in rows[::max(1, -(-len(rows) // cap))]}
    return [item for item in items if id(item) in keep]
