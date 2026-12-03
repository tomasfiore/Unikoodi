"""Reading Units with a trained model: emotions and colours for every node of the tree."""
from __future__ import annotations

import html
from pathlib import Path

import torch

from ..unit import BRANCH, Unit
from .config import COLOURS, FINAL, LABELS, NEUTRAL, WINDOW, WINDOW_DEPTH, palette
from .model import MASK, PAD, load, unit_windows


def _hex(rgb, alpha=None) -> str:
    s = "#" + "".join(f"{max(0, min(255, round(v))):02X}" for v in rgb)
    return s + (f"{max(0, min(255, round(alpha * 255))):02X}" if alpha is not None else "")


def _rgb(hexcode: str) -> list:
    return [int(hexcode[i:i + 2], 16) for i in (1, 3, 5)]


_EMPTY = {"chars": 0, "emo": [0.0] * len(LABELS), "col": [0.0] * len(COLOURS)}


class UnitColourer:
    """Runs a trained model over a Unit and returns its tree with emotions and colours.

    Each node of the result has: path, text, chars (real characters), emotions
    (probability per label), detected (labels over threshold), intensity (strongest
    emotion), colour (dominant colour as #RRGGBBAA, alpha = intensity), colour_name,
    blend (all colours mixed by weight) and palette (weight of each colour).
    Inner nodes have five "children"; 5-character leaf lists have five "characters".
    """

    def __init__(self, path: Path = FINAL):
        self.model, self.vocab, self.thresholds, self.extra = load(path)
        self.palette = palette(self.extra.get("licence_mode"))  # (name, hex) per colour output

    @property
    def layers(self) -> int:
        return self.model.encoder.num_layers

    # --- model passes -------------------------------------------------------

    @torch.no_grad()
    def _read(self, unit: Unit):
        """One batched pass over the Unit's non-empty windows, keeping every layer's states."""
        windows = [w for w in unit_windows(unit) if w[2]]
        if not windows:
            return [], [], None
        ids = torch.tensor([self.vocab.encode_window(text) for _, _, text in windows])
        states, mask = self.model.encoder(ids, all_states=True)
        return windows, states, mask

    @torch.no_grad()
    def _nodes(self, windows, h, mask, top_depth: int) -> dict:
        """Raw node readings keyed by full Unit path, node sizes 5**top_depth down to 5."""
        nodes = {}
        for level in range(top_depth, 0, -1):
            size = BRANCH ** level
            pooled, has = self.model.pool(h, mask, size)
            emo, col = self.model.heads(pooled)
            emo, col = emo.sigmoid(), col.softmax(-1)
            for w, (prefix, _, text) in enumerate(windows):
                for j in range(BRANCH ** (top_depth - level)):  # nodes of this size in the window
                    suffix = Unit.path_at(j, top_depth - level) if top_depth > level else ()
                    chars = max(0, min(size, len(text) - j * size))
                    nodes[prefix + suffix] = ({"chars": chars, "emo": emo[w, j].tolist(),
                                               "col": col[w, j].tolist()} if has[w, j] else _EMPTY)
        return nodes

    @torch.no_grad()
    def _focus(self, windows, h) -> dict:
        """Each character's weight in its window's root pooling, scaled so the window's top is 1."""
        out = {}
        for w, (_, start, text) in enumerate(windows):
            n = min(len(text), WINDOW)
            weights = self.model.pool_score(h[w, :n]).squeeze(-1).softmax(-1)
            for i, v in enumerate((weights / weights.max()).tolist()):
                out[start + i] = round(v, 4)
        return out

    @torch.no_grad()
    def reconstruct(self, unit: Unit) -> list:
        """For every character: what the model guesses there when its 5-char leaf list is hidden.

        Each window is read five times; pass r hides every fifth leaf list starting
        at r (20% of the text, spaced 20 characters apart, close to how the model
        was pretrained), so five passes cover every leaf list.
        Returns (guess, probability) pairs aligned with unit.text.
        """
        texts = [t for _, _, t in unit_windows(unit) if t]
        if not texts:
            return []
        base = torch.tensor([self.vocab.encode_window(t) for t in texts])  # [W, 125]
        ids = base.repeat_interleave(BRANCH, 0)                             # [W*5, 125]
        group = torch.arange(WINDOW) // BRANCH                              # leaf list of each position
        passes = torch.arange(BRANCH).repeat(len(texts))                    # pass r for each row
        hidden = (group[None, :] % BRANCH == passes[:, None]) & (ids != PAD)
        h, _ = self.model.encoder(ids.masked_fill(hidden, MASK))
        p, k = self.model.lm_head(h).softmax(-1).max(-1)                    # [W*5, 125]
        out = []
        for w, text in enumerate(texts):
            for i in range(len(text)):
                row = w * BRANCH + (i // BRANCH) % BRANCH
                out.append((self.vocab.decode(k[row, i].item()), round(p[row, i].item(), 4)))
        return out

    # --- trees --------------------------------------------------------------

    def _describe(self, path, raw, text) -> dict:
        emo, col, chars = raw["emo"], raw["col"], raw["chars"]
        intensity = max(emo[:NEUTRAL]) if chars else 0.0
        ranked = sorted(range(len(COLOURS)), key=lambda k: -col[k])
        top, top_hex = self.palette[ranked[0]]
        blend = [sum(col[k] * _rgb(hex_)[i] for k, (_, hex_) in enumerate(self.palette)) for i in range(3)]
        return {
            "path": list(path),
            "text": text,
            "chars": chars,
            "emotions": {LABELS[k]: round(p, 4) for k, p in enumerate(emo)},
            "detected": [LABELS[k] for k in range(len(LABELS)) if chars and emo[k] >= self.thresholds[k]],
            "intensity": round(intensity, 4),
            "colour": _hex(_rgb(top_hex), intensity),
            "colour_name": top,
            "blend": _hex(blend, intensity),
            "palette": [{"hex": self.palette[k][1], "name": self.palette[k][0],
                         "weight": round(col[k], 4)} for k in ranked if col[k] >= 0.02],
        }

    def _tree(self, unit: Unit, raw: dict, focus=None, guesses=None) -> dict:
        depth = unit.depth()
        padded = unit.padded()

        def build(path):
            start, size = unit.span(path)
            text = unit.text[start:start + size]
            if path in raw:
                reading = raw[path]
            elif size <= WINDOW:  # a window past the end of the text
                reading = _EMPTY
            else:  # above the window size: combine children by character count
                kids = [build(path + (i,)) for i in range(BRANCH)]
                n = sum(k["chars"] for k in kids)
                reading = {"chars": n,
                           "emo": [sum(k["_raw"]["emo"][i] * k["chars"] for k in kids) / max(1, n)
                                   for i in range(len(LABELS))],
                           "col": [sum(k["_raw"]["col"][i] * k["chars"] for k in kids) / max(1, n)
                                   for i in range(len(COLOURS))]}
                node = self._describe(path, reading, text)
                node["_raw"], node["children"] = reading, kids
                return node
            node = self._describe(path, reading, text)
            node["_raw"] = reading
            if depth - len(path) > 1:
                node["children"] = [build(path + (i,)) for i in range(BRANCH)]
            else:  # leaf list: each character carries its leaf's colour
                node["characters"] = []
                for i in range(BRANCH):
                    pos = start + i
                    c = {"char": padded[pos], "colour": node["colour"], "pad": pos >= len(unit.text)}
                    if focus is not None:
                        c["focus"] = focus.get(pos, 0.0)
                    if guesses is not None and pos < len(guesses):
                        c["guess"], c["guess_p"] = guesses[pos]
                    node["characters"].append(c)
            return node

        def strip(n):
            n.pop("_raw", None)
            for k in n.get("children", []):
                strip(k)
            return n

        return strip(build(()))

    def analyse_layers(self, unit: Unit, focus: bool = True, guesses: bool = True) -> list:
        """The Unit's tree as read after each layer: embeddings first, final layer last.

        Only the final tree carries focus and guesses.
        """
        top_depth = min(unit.depth(), WINDOW_DEPTH)
        windows, states, mask = self._read(unit)
        guess = self.reconstruct(unit) if guesses else None
        trees = []
        for k in range(self.layers + 1):
            last = k == self.layers
            raw = self._nodes(windows, states[k], mask, top_depth) if windows else {}
            f = self._focus(windows, states[k]) if (last and focus and windows) else None
            trees.append(self._tree(unit, raw, f, guess if last else None))
        return trees

    def analyse(self, unit: Unit, layer: int | None = None, focus: bool = False,
                guesses: bool = False) -> dict:
        """The Unit's tree, down to its 5-character leaf lists, with emotions and colours per node.

        layer:   read the model after this many transformer layers (None = all).
        focus:   add each character's attention weight ("focus", 0-1).
        guesses: add the model's fill-in guess for each character ("guess", "guess_p").
        """
        k = self.layers if layer is None else layer
        windows, states, mask = self._read(unit)
        raw = self._nodes(windows, states[k], mask, min(unit.depth(), WINDOW_DEPTH)) if windows else {}
        f = self._focus(windows, states[k]) if (focus and windows) else None
        return self._tree(unit, raw, f, self.reconstruct(unit) if guesses else None)

    def colour_tree(self, unit: Unit) -> list:
        """Nested lists shaped exactly like unit.to_nested(), with #RRGGBBAA in place of each character."""
        def walk(node):
            if "characters" in node:
                return [c["colour"] for c in node["characters"]]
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
        lines += [render_text(k, max_depth, indent + 1) for k in node.get("children", []) if k["chars"]]
    return "\n".join(lines)


def render_html(tree: dict) -> str:
    """Text coloured per 5-character leaf list (alpha = intensity), with hover details."""
    spans = []

    def walk(n):
        if "characters" in n:
            if n["chars"]:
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
