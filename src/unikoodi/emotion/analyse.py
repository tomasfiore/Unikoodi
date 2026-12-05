"""Reading Units with a trained model: emotions and colours for every node of the tree."""
from __future__ import annotations

import html
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ..unit import BRANCH, Unit
from .config import COLOURS, EMOTION_COLOURS, FINAL, LABELS, NEUTRAL, WINDOW, WINDOW_DEPTH, palette
from .model import PAD, SPECIALS, load, unit_windows, word_unit


def _hex(rgb, alpha=None) -> str:
    s = "#" + "".join(f"{max(0, min(255, round(v))):02X}" for v in rgb)
    return s + (f"{max(0, min(255, round(alpha * 255))):02X}" if alpha is not None else "")


def _rgb(hexcode: str) -> list:
    return [int(hexcode[i:i + 2], 16) for i in (1, 3, 5)]


def _count(cells) -> int:
    return sum(c is not None for c in cells)


def _span(path, depth: int) -> tuple:
    """(start, size) of the cells under `path` in a Unit of that depth."""
    size = BRANCH ** (depth - len(path))
    return (Unit.index_at(tuple(path)) if path else 0) * size, size


@dataclass
class Readings:
    """What the model makes of a Unit, as arrays: one entry per tree level (0 is the root, depth-1
    the 5-cell leaf lists) holding a row per node in path order.

    words[L]       [5**L] non-empty cells under each node
    emo[k][L]      [5**L, 9] label probabilities after layer k (0 = embeddings); zeros for a node
                   with no words
    col[k][L]      [5**L, 11] colour-output weights after layer k
    focus          [5**depth] each cell's weight in its window's root pooling (window top = 1),
                   for the last layer read; None unless asked for
    guesses        (word, probability) per cell; None unless asked for
    """
    depth: int
    cells: tuple
    words: list
    emo: dict
    col: dict
    focus: np.ndarray | None = None
    guesses: list | None = None

    def span(self, path) -> tuple:
        return _span(path, self.depth)


class UnitColourer:
    """Runs a trained model over a Unit: its emotions and colours at every node of the tree.

    `readings` gives them as arrays (what the viewer sends); `analyse` and `analyse_layers` as
    nested trees, where each node has: path, text, words (cells that are not empty), emotions
    (probability per label), detected (labels over threshold), intensity (strongest emotion),
    colour (dominant colour as #RRGGBBAA, alpha = intensity), colour_name, blend (all colours
    mixed by weight) and palette (weight of each colour). Inner nodes have five "children";
    5-word leaf lists have five "cells", each with its "word" ("" for an empty cell), "pad"
    and colour.

    A node's colour is the colour of its strongest label (EMOTION_COLOURS, as the viewer's
    emotion list shows it), with the strongest emotion's probability as alpha; "blend" mixes
    every label's colour by its probability; "colour_output" is the colour head's own top output.

    Every method takes a text or a Unit and works on its word Unit (`word_unit`).
    """

    def __init__(self, path: Path = FINAL):
        self.model, self.vocab, self.thresholds, self.extra = load(path)
        self.palette = palette(self.extra.get("licence_mode"))  # (name, hex) per colour output
        self._label_rgb = np.array([_rgb(EMOTION_COLOURS[label][1]) for label in LABELS], np.float64)

    @property
    def layers(self) -> int:
        return self.model.encoder.num_layers

    # --- the model's readings -------------------------------------------------

    @torch.no_grad()
    def readings(self, unit, layers=None, focus: bool = False, guesses: bool = False) -> Readings:
        """Every node's emotions and colours, after each layer (`layers`: None for all, or one
        layer number). Nodes inside a 125-word window are read by the model's pooling at their
        size; bigger nodes combine their children, weighted by words."""
        unit = word_unit(unit)
        depth, cells = unit.depth(), unit.cells
        present = np.zeros(BRANCH ** depth, bool)
        present[:len(cells)] = [c is not None for c in cells]
        words = [present.reshape(BRANCH ** level, -1).sum(1) for level in range(depth)]
        ks = list(range(self.layers + 1)) if layers is None else [layers]
        top = min(depth, WINDOW_DEPTH)                 # node levels the model reads inside a window
        windows = unit_windows(unit)
        live = [i for i, (_, _, w) in enumerate(windows) if _count(w)]
        emo = {k: [np.zeros((BRANCH ** level, len(LABELS))) for level in range(depth)] for k in ks}
        col = {k: [np.zeros((BRANCH ** level, len(COLOURS))) for level in range(depth)] for k in ks}
        focus_out = np.zeros(BRANCH ** depth) if focus else None
        if live:
            ids = self.vocab.batch([windows[i][2] for i in live], WINDOW)
            states, mask = self.model.encoder(ids, all_states=True)
            for k in ks:
                h = states[k]
                for size_level in range(1, top + 1):  # nodes of 5**size_level cells
                    pooled, has = self.model.pool(h, mask, BRANCH ** size_level)
                    e, c = self.model.heads(pooled)
                    keep = has.unsqueeze(-1)
                    e, c = e.sigmoid() * keep, c.softmax(-1) * keep
                    per_window = BRANCH ** (top - size_level)
                    level = depth - size_level
                    for out, values in ((emo[k][level], e), (col[k][level], c)):
                        full = np.zeros((len(windows), per_window, values.shape[-1]))
                        full[live] = values[:, :per_window].numpy()
                        out[:] = full.reshape(-1, values.shape[-1])
                for level in range(depth - top - 1, -1, -1):   # above the windows
                    w = words[level + 1].reshape(-1, BRANCH, 1)
                    total = np.maximum(1, w.sum(1))
                    for out in (emo[k], col[k]):
                        out[level] = (out[level + 1].reshape(-1, BRANCH, out[level + 1].shape[-1]) * w).sum(1) / total
            if focus:
                scores = self.model.pool_score(states[ks[-1]]).squeeze(-1).masked_fill(mask, -1e4)
                weights = scores.softmax(-1)
                weights = (weights / weights.max(-1, keepdim=True).values).numpy()
                for row, i in enumerate(live):
                    start, n = windows[i][1], len(windows[i][2])
                    focus_out[start:start + n] = np.where(mask[row, :n].numpy(), 0.0, weights[row, :n])
        return Readings(depth, cells, words, emo, col, focus_out,
                        self.reconstruct(unit) if guesses else None)

    @torch.no_grad()
    def reconstruct(self, unit) -> list:
        """For every cell: the word the model guesses there when its 5-word leaf list is hidden.

        Each window is read five times; pass r hides every fifth leaf list starting
        at r (20% of the words, spaced 20 words apart, close to how the model was
        pretrained), so five passes cover every leaf list.
        Takes a text, a Unit or a list of words; returns (guess, probability) pairs aligned
        with its cells ("", 0.0 for an empty cell).
        """
        if isinstance(unit, (list, tuple)):
            unit = Unit.from_values(unit)
        windows = [words for _, _, words in unit_windows(unit)]
        while windows and not _count(windows[-1]):
            windows.pop()
        if not windows:
            return []
        base = self.vocab.batch(windows, WINDOW)                            # [W, 125, MAX_WORD+1]
        ids = base.repeat_interleave(BRANCH, 0)
        present = ids[..., -1] != PAD
        group = torch.arange(WINDOW) // BRANCH                              # leaf list of each position
        passes = torch.arange(BRANCH).repeat(len(windows))                  # pass r for each row
        hidden = ((group[None, :] % BRANCH == passes[:, None]) & present).unsqueeze(-1)
        masked = ids.masked_fill(hidden, PAD) + hidden * torch.tensor(self.vocab.MASK_ROW)
        h, _ = self.model.encoder(masked)
        logits = self.model.lm_head(h)
        logits[..., :len(SPECIALS)] = float("-inf")                         # guesses are real words
        p, k = logits.softmax(-1).max(-1)                                   # [W*5, 125]
        out = []
        for w, words in enumerate(windows):
            for i, word in enumerate(words):
                row = w * BRANCH + (i // BRANCH) % BRANCH
                out.append((self.vocab.decode(k[row, i].item()), round(p[row, i].item(), 4))
                           if word is not None else ("", 0.0))
        return out

    # --- trees --------------------------------------------------------------

    def _level_nodes(self, emo: np.ndarray, col: np.ndarray, words: np.ndarray) -> list:
        """The description of every node on one level, computed for the whole level at once."""
        intensity = np.where(words > 0, emo[:, :NEUTRAL].max(1), 0.0)
        strongest = emo.argmax(1)
        ranked = np.argsort(-col, axis=1, kind="stable")
        blend = (emo @ self._label_rgb) / np.maximum(emo.sum(1, keepdims=True), 1e-9)
        detected = (emo >= np.array(self.thresholds)) & (words > 0)[:, None]
        out = []
        for i in range(len(words)):
            label = LABELS[strongest[i]]
            name, hexcode = EMOTION_COLOURS[label]
            out.append({
                "words": int(words[i]),
                "emotions": {LABELS[k]: round(float(p), 4) for k, p in enumerate(emo[i])},
                "detected": [LABELS[k] for k in range(len(LABELS)) if detected[i, k]],
                "intensity": round(float(intensity[i]), 4),
                "emotion": label,
                "colour": _hex(_rgb(hexcode), intensity[i]),
                "colour_name": name,
                "colour_output": self.palette[ranked[i, 0]][0],
                "blend": _hex(blend[i], intensity[i]),
                "palette": [{"hex": self.palette[k][1], "name": self.palette[k][0],
                             "weight": round(float(col[i, k]), 4)} for k in ranked[i] if col[i, k] >= 0.02],
            })
        return out

    def tree(self, r: Readings, layer: int) -> dict:
        """The nested tree of one layer's readings."""
        levels = [self._level_nodes(r.emo[layer][level], r.col[layer][level], r.words[level])
                  for level in range(r.depth)]
        padded = r.cells + (None,) * (BRANCH ** r.depth - len(r.cells))

        def build(path):
            level, index = len(path), Unit.index_at(path) if path else 0
            start, size = _span(path, r.depth)
            node = {"path": list(path),
                    "text": "".join(c for c in padded[start:start + size] if c is not None),
                    **levels[level][index]}
            if level < r.depth - 1:
                node["children"] = [build(path + (i,)) for i in range(BRANCH)]
            else:  # leaf list: each word carries its leaf's colour
                node["cells"] = []
                for i in range(BRANCH):
                    pos = start + i
                    c = {"word": padded[pos] or "", "colour": node["colour"], "pad": padded[pos] is None}
                    if r.focus is not None:
                        c["focus"] = round(float(r.focus[pos]), 4)
                    if r.guesses is not None and pos < len(r.guesses):
                        c["guess"], c["guess_p"] = r.guesses[pos]
                    node["cells"].append(c)
            return node

        return build(())

    def analyse_layers(self, unit, focus: bool = True, guesses: bool = True) -> list:
        """The Unit's tree as read after each layer: embeddings first, final layer last.

        Only the final tree carries focus and guesses.
        """
        r = self.readings(unit, focus=focus, guesses=guesses)
        bare = Readings(r.depth, r.cells, r.words, r.emo, r.col)
        return [self.tree(r if k == self.layers else bare, k) for k in range(self.layers + 1)]

    def analyse(self, unit, layer: int | None = None, focus: bool = False,
                guesses: bool = False) -> dict:
        """The Unit's tree, down to its 5-word leaf lists, with emotions and colours per node.

        layer:   read the model after this many transformer layers (None = all).
        focus:   add each word's attention weight ("focus", 0-1).
        guesses: add the model's fill-in guess for each word ("guess", "guess_p").
        """
        k = self.layers if layer is None else layer
        return self.tree(self.readings(unit, layers=k, focus=focus, guesses=guesses), k)

    def colour_tree(self, unit) -> list:
        """Nested lists shaped like word_unit(unit).to_nested(), with #RRGGBBAA in place of each word."""
        def walk(node):
            if "cells" in node:
                return [c["colour"] for c in node["cells"]]
            return [walk(k) for k in node["children"]]
        return walk(self.analyse(unit))


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def render_text(node, max_depth: int = 2, indent: int = 0) -> str:
    top = sorted(((p, e) for e, p in node["emotions"].items() if e != "neutral"), reverse=True)[:3]
    label = ".".join(map(str, node["path"])) or "root"
    snippet = node["text"][:50].replace("\n", " ") + ("…" if len(node["text"]) > 50 else "")
    lines = [f"{'  ' * indent}{label:<8} {node['colour']} {node['colour_name']:<7} "
             f"int {node['intensity']:.2f}  " + ", ".join(f"{e} {p:.2f}" for p, e in top) +
             f"  | {snippet!r}"]
    if indent < max_depth:
        lines += [render_text(k, max_depth, indent + 1) for k in node.get("children", []) if k["words"]]
    return "\n".join(lines)


def render_html(tree: dict) -> str:
    """Text coloured per 5-word leaf list (alpha = intensity), with hover details."""
    spans = []

    def walk(n):
        if "cells" in n:
            if n["words"]:
                tip = f"{n['colour']} {n['colour_name']} · " + ", ".join(
                    f"{e} {p:.2f}" for e, p in n["emotions"].items() if p >= 0.2)
                spans.append(f'<span style="background:{n["colour"]}" title="{html.escape(tip)}">'
                             f'{html.escape(n["text"])}</span>')
        else:
            for k in n["children"]:
                walk(k)

    walk(tree)
    rows = "".join(f'<li><span class="sw" style="background:{p["hex"]}"></span>{p["name"]} '
                   f'{p["weight"]:.2f}</li>' for p in tree["palette"])
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Unit emotion colours</title>
<style>body{{font:16px/1.7 system-ui;max-width:52rem;margin:2rem auto;padding:0 1rem}}
.text{{white-space:pre-wrap;font-family:ui-monospace,monospace}}
.sw{{display:inline-block;width:1em;height:1em;margin-right:.4em;vertical-align:middle;border:1px solid #888}}
ul{{list-style:none;padding:0}}</style></head><body>
<h2><span class="sw" style="background:{tree['colour']}"></span>{tree['colour']}
 · intensity {tree['intensity']:.2f}</h2>
<p>Detected: {', '.join(tree['detected']) or 'none'}</p><ul>{rows}</ul>
<div class="text">{''.join(spans)}</div></body></html>"""
