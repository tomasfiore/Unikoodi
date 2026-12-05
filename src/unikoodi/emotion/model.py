"""The model: a transformer over word cells whose positions are Unit paths, plus its heads.

The model reads a Unit's leaves, which are words. Each word cell becomes one vector, built
from its characters (so no word is ever unknown, and inflected forms share their stem's
letters) plus a hashed embedding of the word itself (so frequent words get a meaning of
their own). The transformer reads one depth-3 branch, 125 words, at a time; each position
is told its Unit path. Pretraining hides whole 5-word leaf lists and predicts their words
from a word vocabulary, which also gives the fill-in guesses.

A model made with pictures=True also reads faces (unikoodi.emotion.faces): a 125 x 125 picture
Unit whose 125 depth-3 branches are its tokens, positioned by their paths like words, through
the same transformer and heads. A float input is a picture, an integer one is words.
"""
from __future__ import annotations

import os
import time
import zlib
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn

from .. import cells as _cells
from ..unit import BRANCH, Unit
from .config import COLOURS, LABELS, WINDOW, WINDOW_DEPTH

PAD, UNK, MASK = 0, 1, 2
SPECIALS = ["<pad>", "<unk>", "<mask>"]
MAX_WORD = 16       # characters read per word: a longer word keeps its first 12 and last 4
BUCKETS = 1 << 15   # hashed word embeddings (0 = padding, 1 = mask)


def _word_chars(word: str) -> str:
    return word if len(word) <= MAX_WORD else word[:12] + word[-4:]


def _bucket(word: str) -> int:
    return 2 + zlib.crc32(word.encode("utf-8", "surrogatepass")) % (BUCKETS - 2)


class Vocab:
    """Characters the model reads words with, and words it can guess.

    `encode` turns a list of words into rows of MAX_WORD character ids followed by the
    word's hash bucket; a padding row is all PAD (bucket 0), a hidden word is MASK, bucket 1.
    """

    def __init__(self, chars, words=()):
        self.itos = SPECIALS + list(chars)
        self.stoi = {c: i for i, c in enumerate(self.itos)}
        self.words = SPECIALS + list(words)
        self.word_ids = {w: i for i, w in enumerate(self.words)}
        self._rows: dict = {}

    @classmethod
    def build(cls, texts, min_count: int = 5, max_chars: int = 1000, max_words: int = 16000,
              min_word_count: int = 3) -> Vocab:
        chars, words = Counter(), Counter()
        for t in texts:
            chars.update(t)
            words.update(_cells.TOKEN.findall(t))
        return cls([c for c, n in chars.most_common(max_chars) if n >= min_count],
                   [w for w, n in words.most_common(max_words) if n >= min_word_count])

    def __len__(self) -> int:
        return len(self.itos)

    def row(self, word: str) -> list:
        """MAX_WORD character ids and the hash bucket of one word."""
        row = self._rows.get(word)
        if row is None:
            ids = [self.stoi.get(c, UNK) for c in _word_chars(word)]
            row = ids + [PAD] * (MAX_WORD - len(ids)) + [_bucket(word)]
            if len(self._rows) < 500_000:
                self._rows[word] = row
        return row

    PAD_ROW = [PAD] * (MAX_WORD + 1)
    MASK_ROW = [MASK] + [PAD] * (MAX_WORD - 1) + [1]

    def encode(self, words, length: int = WINDOW) -> list:
        """One window: `length` rows, the words (None = an empty cell) then padding."""
        rows = [self.row(w) if w else self.PAD_ROW for w in list(words)[:length]]
        return rows + [self.PAD_ROW] * (length - len(rows))

    def batch(self, windows, length: int | None = None) -> torch.Tensor:
        """[batch, length, MAX_WORD + 1] for word lists or texts; length defaults to the
        fewest whole 25-word branches that fit the longest (at most a window)."""
        windows = [_cells.TOKEN.findall(w) if isinstance(w, str) else w for w in windows]
        if length is None:
            longest = max([min(len(w), WINDOW) for w in windows] + [1])
            length = min(WINDOW, -(-longest // BRANCH ** 2) * BRANCH ** 2)
        return torch.tensor([self.encode(w, length) for w in windows], dtype=torch.long)

    def target(self, word) -> int:
        """The word's id among the words the model can guess (UNK if it is not one of them)."""
        return self.word_ids.get(word, UNK) if word else PAD

    def decode(self, i: int) -> str:
        return self.words[i] if i >= len(SPECIALS) else "?"


def word_unit(unit) -> Unit:
    """What the model reads: a text as its word Unit, or a Unit with its cells as words.

    Cells that are not words (ints, booleans, colours, unorms) are read as their one-character
    format-1 spelling, or their text when they have none.
    """
    if isinstance(unit, str):
        return Unit(unit)
    if all(c is None or isinstance(c, str) for c in unit.cells):
        return unit

    def spell(c):
        if c is None or isinstance(c, str):
            return c
        try:
            return _cells.encode_v1(c)
        except ValueError:
            return str(c)
    return Unit.from_values(map(spell, unit.cells))


def unit_windows(unit) -> list:
    """A word Unit as its depth-3 branches: (path prefix, first cell, words) per branch.

    A Unit of depth <= 3 is a single window with an empty prefix; deeper Units give one
    window per 125-word branch, addressed by the first depth-3 steps of its path. Words
    are the branch's cells without the padding at the end (a window past the end of the
    Unit is empty).
    """
    unit = word_unit(unit)
    depth, cells = unit.depth(), unit.cells
    if depth <= WINDOW_DEPTH:
        return [((), 0, cells)]
    count = BRANCH ** (depth - WINDOW_DEPTH)
    return [(Unit.path_at(i, depth - WINDOW_DEPTH), i * WINDOW, cells[i * WINDOW:(i + 1) * WINDOW])
            for i in range(count)]


class UnitEncoder(nn.Module):
    """Transformer over word cells (or picture branches) whose position signal is each cell's
    Unit path."""

    def __init__(self, vocab_size: int, d: int = 192, layers: int = 4, heads: int = 4,
                 dropout: float = 0.1, buckets: int = BUCKETS, pictures: bool = False):
        super().__init__()
        self.d = d
        self.char = nn.Embedding(vocab_size, d, padding_idx=PAD)
        self.char_pos = nn.Embedding(MAX_WORD, d)
        self.spell = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, d))
        self.bucket = nn.Embedding(buckets, d, padding_idx=0)
        self.step = nn.Embedding(WINDOW_DEPTH * BRANCH, d)  # one embedding per (level, 0-4 step)
        paths = torch.tensor([Unit.path_at(i, WINDOW_DEPTH) for i in range(WINDOW)])
        self.register_buffer("step_idx", paths + torch.arange(WINDOW_DEPTH) * BRANCH, persistent=False)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        if pictures:
            self.add_pictures()

    def add_pictures(self):
        """Give the encoder a way to read pictures: a branch's 125 grey values -> one vector,
        plus a learned marker saying "this is a picture"."""
        if not hasattr(self, "pixels"):
            self.pixels = nn.Sequential(nn.Linear(WINDOW, self.d), nn.GELU(), nn.Linear(self.d, self.d))
            self.picture = nn.Parameter(torch.zeros(self.d))

    @property
    def num_layers(self) -> int:
        return len(self.enc.layers)

    def embed(self, ids):
        """[batch, L, MAX_WORD + 1] -> word vectors [batch, L, d]: spelling and hashed word."""
        chars, bucket = ids[..., :MAX_WORD], ids[..., MAX_WORD]
        present = (chars != PAD).unsqueeze(-1)
        e = self.char(chars) + self.char_pos.weight
        mean = (e * present).sum(-2) / present.sum(-2).clamp(min=1)
        peak = e.masked_fill(~present, -1e4).max(-2).values.masked_fill(~present.any(-2), 0.0)
        return self.spell(torch.cat([mean, peak], -1)) + self.bucket(bucket)

    def forward(self, ids, upto: int | None = None, all_states: bool = False):
        """ids: words [batch, L, MAX_WORD + 1] (long), L a multiple of 25 (whole depth-2 branches)
        and at most 125; or pictures [batch, 125, 125] (float, 0-1), one row per depth-3 branch.

        Returns (hidden, pad_mask). `upto` stops after that many transformer layers
        (0 = embeddings only). With `all_states`, hidden is a list with the reading
        after every layer, embeddings first, so the model can be inspected layer by layer.
        """
        if ids.is_floating_point():
            if not hasattr(self, "pixels"):
                raise ValueError("this model was trained on words only; it cannot read pictures")
            mask = torch.zeros(ids.shape[:2], dtype=torch.bool, device=ids.device)
            x = self.pixels(ids) + self.picture
        else:
            mask = ids[..., MAX_WORD] == PAD
            x = self.embed(ids)
        x = x + self.step(self.step_idx[:ids.shape[1]]).sum(1)
        states = [x]
        for layer in self.enc.layers[:upto]:
            x = layer(x, src_key_padding_mask=mask)
            states.append(x)
        if all_states:
            return [self.norm(s) for s in states], mask
        return self.norm(x), mask


class EmotionColourModel(nn.Module):
    def __init__(self, vocab_size: int, words: int, d: int = 192, layers: int = 4, heads: int = 4,
                 dropout: float = 0.1, buckets: int = BUCKETS, pictures: bool = False):
        super().__init__()
        self.config = dict(vocab_size=vocab_size, words=words, d=d, layers=layers, heads=heads,
                           dropout=dropout, buckets=buckets, pictures=pictures)
        self.encoder = UnitEncoder(vocab_size, d, layers, heads, dropout, buckets, pictures)
        self.lm_head = nn.Linear(d, words)
        self.pool_score = nn.Linear(d, 1)
        self.emo_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, len(LABELS)))
        # Colour is inferred from the hidden state *and* the predicted emotions.
        self.col_head = nn.Sequential(nn.Linear(d + len(LABELS), d), nn.GELU(),
                                      nn.Linear(d, len(COLOURS)))

    @property
    def pictures(self) -> bool:
        return self.config.get("pictures", False)

    def add_pictures(self):
        """Let a words-only model (a pretrained one) learn to read pictures too."""
        self.encoder.add_pictures()
        self.config["pictures"] = True

    def pool(self, h, mask, group: int):
        """Attention-pool consecutive groups of `group` words (a Unit node of that size)."""
        B, L, D = h.shape
        s = self.pool_score(h).squeeze(-1).masked_fill(mask, -1e4).view(B, L // group, group)
        w = s.softmax(-1).unsqueeze(-1)
        pooled = (w * h.view(B, L // group, group, D)).sum(2)
        has_text = (~mask).view(B, L // group, group).any(-1)
        return pooled, has_text

    def heads(self, pooled):
        emo = self.emo_head(pooled)
        col = self.col_head(torch.cat([pooled, emo.sigmoid()], -1))
        return emo, col

    def forward(self, ids):
        """Emotion and colour logits for the whole input (the root node)."""
        h, mask = self.encoder(ids)
        pooled, _ = self.pool(h, mask, ids.shape[1])
        emo, col = self.heads(pooled)
        return emo[:, 0], col[:, 0]


# Checkpoint layout version. Bump it when the saved keys change, and teach `load` to
# read the older layouts, so models trained today keep loading in future code.
#   0  (unversioned) state, config, vocab, thresholds, extra    character model
#   1  adds format and created (unix time)                      character model
#   2  reads words: adds words (the guessable words); config gains words and buckets
FORMAT = 2


def atomic_save(obj, path: Path):
    """torch.save via a temporary file, so a reader never sees a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save(model, vocab, path: Path, thresholds=None, extra=None, quiet: bool = False):
    """Save weights, vocabulary, thresholds and `extra` info (stage, scores, settings).

    The file holds only tensors and plain data, so it loads with weights_only=True.
    """
    atomic_save({"format": FORMAT, "created": time.time(), "state": model.state_dict(),
                 "config": model.config, "vocab": vocab.itos[len(SPECIALS):],
                 "words": vocab.words[len(SPECIALS):],
                 "thresholds": list(thresholds or [0.5] * len(LABELS)), "extra": extra or {}}, path)
    if not quiet:
        print(f"saved {path}")


def load(path: Path):
    """(model in eval mode, vocab, detection thresholds, extra info) from a checkpoint."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    version = ck.get("format", 0)
    if version > FORMAT:
        raise ValueError(f"{path} has checkpoint format {version}; this code reads up to {FORMAT}")
    if version < 2:
        raise ValueError(f"{path} is a character model from before Units held words; "
                         "retrain it (unikoodi emotion train)")
    model = EmotionColourModel(**ck["config"])
    model.load_state_dict(ck["state"])
    model.eval()
    return model, Vocab(ck["vocab"], ck["words"]), ck["thresholds"], ck.get("extra", {})
