"""The model: a character transformer whose positions are Unit paths, plus its heads."""
from __future__ import annotations

import os
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn

from ..unit import BRANCH, Unit
from .config import COLOURS, LABELS, WINDOW, WINDOW_DEPTH

PAD, UNK, MASK = 0, 1, 2
SPECIALS = ["<pad>", "<unk>", "<mask>"]


class CharVocab:
    def __init__(self, chars):
        self.itos = SPECIALS + list(chars)
        self.stoi = {c: i for i, c in enumerate(self.itos)}

    @classmethod
    def build(cls, texts, min_count: int = 5, max_size: int = 1000) -> CharVocab:
        counts = Counter()
        for t in texts:
            counts.update(t)
        return cls([c for c, n in counts.most_common(max_size) if n >= min_count])

    def __len__(self) -> int:
        return len(self.itos)

    def encode_window(self, text: str) -> list:
        """One depth-3 branch: the characters, then PAD where the Unit would hold padding."""
        ids = [self.stoi.get(c, UNK) for c in text[:WINDOW]]
        return ids + [PAD] * (WINDOW - len(ids))

    def decode(self, i: int) -> str:
        return self.itos[i] if i >= len(SPECIALS) else "?"


def unit_windows(unit: Unit) -> list:
    """A Unit as its depth-3 branches: (path prefix, start index, real text) per branch.

    A Unit of depth <= 3 is a single window with an empty prefix; deeper Units
    give one window per 125-character branch, addressed by the first
    depth-3 steps of its path. Windows past the end of the text have empty text.
    """
    depth = unit.depth()
    if depth <= WINDOW_DEPTH:
        return [((), 0, unit.text)]
    count = BRANCH ** (depth - WINDOW_DEPTH)
    return [(Unit.path_at(i, depth - WINDOW_DEPTH), i * WINDOW, unit.text[i * WINDOW:(i + 1) * WINDOW])
            for i in range(count)]


class UnitEncoder(nn.Module):
    """Character transformer whose position signal is each character's Unit path."""

    def __init__(self, vocab_size: int, d: int = 192, layers: int = 4, heads: int = 4,
                 dropout: float = 0.1):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, d, padding_idx=PAD)
        self.step = nn.Embedding(WINDOW_DEPTH * BRANCH, d)  # one embedding per (level, 0-4 step)
        paths = torch.tensor([Unit.path_at(i, WINDOW_DEPTH) for i in range(WINDOW)])
        self.register_buffer("step_idx", paths + torch.arange(WINDOW_DEPTH) * BRANCH, persistent=False)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)

    @property
    def num_layers(self) -> int:
        return len(self.enc.layers)

    def forward(self, ids, upto: int | None = None, all_states: bool = False):
        """ids: [batch, L] with L a multiple of 25 (whole depth-2 branches), at most 125.

        Returns (hidden, pad_mask). `upto` stops after that many transformer layers
        (0 = embeddings only). With `all_states`, hidden is a list with the reading
        after every layer, embeddings first, so the model can be inspected layer by layer.
        """
        mask = ids == PAD
        x = self.tok(ids) + self.step(self.step_idx[:ids.shape[1]]).sum(1)
        states = [x]
        for layer in self.enc.layers[:upto]:
            x = layer(x, src_key_padding_mask=mask)
            states.append(x)
        if all_states:
            return [self.norm(s) for s in states], mask
        return self.norm(x), mask


class EmotionColourModel(nn.Module):
    def __init__(self, vocab_size: int, d: int = 192, layers: int = 4, heads: int = 4,
                 dropout: float = 0.1):
        super().__init__()
        self.config = dict(vocab_size=vocab_size, d=d, layers=layers, heads=heads, dropout=dropout)
        self.encoder = UnitEncoder(vocab_size, d, layers, heads, dropout)
        self.lm_head = nn.Linear(d, vocab_size)
        self.pool_score = nn.Linear(d, 1)
        self.emo_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, len(LABELS)))
        # Colour is inferred from the hidden state *and* the predicted emotions.
        self.col_head = nn.Sequential(nn.Linear(d + len(LABELS), d), nn.GELU(),
                                      nn.Linear(d, len(COLOURS)))

    def pool(self, h, mask, group: int):
        """Attention-pool consecutive groups of `group` characters (a Unit node of that size)."""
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
#   0  (unversioned) state, config, vocab, thresholds, extra
#   1  adds format and created (unix time)
FORMAT = 1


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
                 "thresholds": list(thresholds or [0.5] * len(LABELS)), "extra": extra or {}}, path)
    if not quiet:
        print(f"saved {path}")


def load(path: Path):
    """(model in eval mode, vocab, detection thresholds, extra info) from a checkpoint."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    version = ck.get("format", 0)
    if version > FORMAT:
        raise ValueError(f"{path} has checkpoint format {version}; this code reads up to {FORMAT}")
    model = EmotionColourModel(**ck["config"])
    model.load_state_dict(ck["state"])
    model.eval()
    return model, CharVocab(ck["vocab"]), ck["thresholds"], ck.get("extra", {})
