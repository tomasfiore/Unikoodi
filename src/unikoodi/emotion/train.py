"""Training: language pretraining, supervised emotion/colour learning, and REINFORCE.

Every stage can be interrupted and resumed exactly. Each stage takes a `state`
(resume point, or None for a fresh start) and a `checkpoint` callback that it calls
every `resume_every` steps with everything needed to continue: weights, optimiser,
random-number generators and the position in the data. `run` saves those to
models/resume.pt, and `run(resume=True)` continues from that file. Pretraining and
supervised training resume bit-for-bit; RL resumes with a fresh batch order.
"""
from __future__ import annotations

import copy
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .. import cells as _cells
from ..licences import commercial_use, describe
from ..unit import BRANCH
from . import faces
from .config import COLOURS, EMOTIONS, FINAL, LABELS, LICENCE_SOURCES, LIVE, METRICS, MODEL_DIR, WINDOW
from .data import ColourLexicon, build_datasets, load_books
from .model import FORMAT, PAD, SPECIALS, UNK, EmotionColourModel, Vocab, atomic_save, load, save

RESUME = MODEL_DIR / "resume.pt"
STAGES = ["pretrain", "sft", "rl"]


# ---------------------------------------------------------------------------
# Progress for the viewer
# ---------------------------------------------------------------------------

def log_metric(**kw):
    """Append one training event for the viewer (models/metrics.jsonl)."""
    METRICS.parent.mkdir(parents=True, exist_ok=True)
    with open(METRICS, "a", encoding="utf-8") as f:
        f.write(json.dumps({"time": time.time(), **kw}) + "\n")


def trim_metrics(stage: str, step: int):
    """On resume, drop events logged after the resume point so charts don't double back."""
    if not METRICS.exists():
        return
    later = STAGES[STAGES.index(stage) + 1:] + ["final"]
    kept = []
    for line in METRICS.read_text(encoding="utf-8").splitlines():
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        if e.get("stage") in later:
            continue
        if e.get("stage") == stage and e.get("step") is not None and e["step"] > step:
            continue
        kept.append(line)
    METRICS.write_text("".join(k + "\n" for k in kept), encoding="utf-8")


SNAPSHOT_TERMS: dict = {}  # licence terms of the current run, copied into every snapshot


def snapshot(model, vocab, stage: str, step: int):
    """Save the model as it is right now to models/live.pt for the viewer."""
    save(model, vocab, LIVE, extra={"stage": stage, "step": step, **SNAPSHOT_TERMS}, quiet=True)


def _rounded(report: dict, digits: int = 4) -> dict:
    return {k: round(v, digits) for k, v in report.items()}


class Progress:
    """Console line, metrics event and snapshot at fixed step intervals."""

    def __init__(self, stage: str, total: int, model, vocab, resumed: bool = False,
                 log_every=25, snap_every=250, print_every=100):
        self.stage, self.total, self.model, self.vocab = stage, total, model, vocab
        self.log_every, self.snap_every, self.print_every = log_every, snap_every, print_every
        self.t0, self.first = time.time(), None
        if not resumed:
            log_metric(stage=stage, event="begin", total=total)

    def step(self, step: int, **values):
        if self.first is None:
            self.first = step
        last = step == self.total - 1
        if step % self.log_every == 0:
            log_metric(stage=self.stage, step=step,
                       **{k: (round(v, 5) if isinstance(v, float) else v) for k, v in values.items()})
        if step % self.snap_every == 0 or last:
            snapshot(self.model, self.vocab, self.stage, step)
        if step % self.print_every == 0 or last:
            per = (time.time() - self.t0) / (step - self.first + 1)
            shown = "  ".join(f"{k} {v:.3f}" for k, v in values.items() if isinstance(v, float))
            print(f"[{self.stage}] step {step:5d}/{self.total}  {shown}  {per:.2f}s/step  "
                  f"eta {per * (self.total - step - 1) / 60:.1f} min", flush=True)

    def validation(self, step: int, report: dict):
        print(f"[{self.stage}] step {step} val {json.dumps(_rounded(report, 3))}", flush=True)
        log_metric(stage=self.stage, step=step, event="val", **_rounded(report))
        snapshot(self.model, self.vocab, self.stage, step)


# ---------------------------------------------------------------------------
# Resume points
# ---------------------------------------------------------------------------

def _rng_state() -> dict:
    return {"python": random.getstate(), "torch": torch.get_rng_state()}


def _set_rng(state: dict):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])


def resume_point(stage: str, step: int, model, opt, **extra) -> dict:
    """Everything a stage needs to continue after `step` (copied, so training can go on)."""
    return {"stage": stage, "step": step, "model": copy.deepcopy(model.state_dict()),
            "opt": copy.deepcopy(opt.state_dict()), "rng": _rng_state(), **extra}


def _restore(state, model, opt):
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["opt"])
    _set_rng(state["rng"])


# ---------------------------------------------------------------------------
# Batching and evaluation
# ---------------------------------------------------------------------------

def _lr(step, total, peak, warmup=100):
    if step < warmup:
        return peak * (step + 1) / warmup
    return peak * 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))


def _optimise(opt, model, loss, lr=None):
    if lr is not None:
        for g in opt.param_groups:
            g["lr"] = lr
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()


def plan_batches(items, batch: int, shuffle: bool) -> list:
    """Index lists for one pass over `items`: texts grouped with texts of similar length, faces
    with faces (a batch is one kind of input)."""
    order = list(range(len(items)))
    if shuffle:
        random.shuffle(order)
    groups = []
    pool = batch * 50
    texts = [j for j in order if "face" not in items[j]]
    faces = [j for j in order if "face" in items[j]]
    for i in range(0, len(texts), pool):
        part = sorted(texts[i:i + pool], key=lambda j: len(items[j]["text"]))
        groups += [part[k:k + batch] for k in range(0, len(part), batch)]
    groups += [faces[k:k + batch] for k in range(0, len(faces), batch)]
    if shuffle:
        random.shuffle(groups)
    return groups


def item_words(item) -> list:
    """An item's text as the word cells the model reads (one window at most), cached."""
    words = item.get("words")
    if words is None:
        words = item["words"] = _cells.tokenize(item["text"])[:WINDOW]
    return words


_AUGMENT = np.random.default_rng(0)


def make_batch(items, idx, vocab, augment: bool = False):
    """Tensors for one batch: words trimmed to the fewest 25-word branches that fit, or faces as
    picture-Unit tokens (with `augment`, mirrored, shifted and re-lit at random)."""
    chunk = [items[j] for j in idx]
    if "face" in chunk[0]:
        pictures = np.stack([it["face"] for it in chunk])
        ids = faces.tokens(faces.augment(pictures, _AUGMENT) if augment else pictures)
    else:
        ids = vocab.batch([item_words(it) for it in chunk])
    y = torch.tensor([it["y"] for it in chunk])
    col = torch.tensor([it["col"] or [0.0] * len(COLOURS) for it in chunk])
    has_col = torch.tensor([it["col"] is not None for it in chunk])
    return ids, y, col, has_col, label_mask(chunk)


def label_mask(items) -> torch.Tensor:
    """1 where an item's source annotates the label, 0 where the label is unknown."""
    return torch.tensor([it.get("m") or [1.0] * len(LABELS) for it in items])


def batches(items, vocab, batch, shuffle, with_index=False, augment=False):
    for idx in plan_batches(items, batch, shuffle):
        b = make_batch(items, idx, vocab, augment)
        yield (*b, idx) if with_index else b


def endless_batches(items, vocab, batch):
    while True:
        yield from batches(items, vocab, batch, True, augment=True)


@torch.no_grad()
def predict(model, items, vocab, batch: int = 256):
    model.eval()
    E = torch.zeros(len(items), len(LABELS))
    C = torch.zeros(len(items), len(COLOURS))
    for ids, _, _, _, _, idx in batches(items, vocab, batch, False, with_index=True):
        e, c = model(ids)
        E[idx] = e.sigmoid()
        C[idx] = c.softmax(-1)
    return E, C


def _f1(pred, gold) -> float:
    tp = (pred & gold).sum().item()
    return 2 * tp / max(1, 2 * tp + (pred & ~gold).sum().item() + (~pred & gold).sum().item())


def macro_f1(probs, Y, thresholds, M=None) -> float:
    """Mean F1 over the 8 emotions (neutral excluded), each over the items that annotate it
    (M: label mask); emotions no item annotates are left out of the mean."""
    scores = []
    for k in range(len(EMOTIONS)):
        rows = slice(None) if M is None else M[:, k] > 0
        if M is None or rows.any():
            scores.append(_f1(probs[rows, k] >= thresholds[k], Y[rows, k] > 0))
    return sum(scores) / max(1, len(scores))


def tune_thresholds(probs, Y, M=None) -> list:
    """Per-label detection threshold that maximises that label's F1 on validation data."""
    grid = [x / 20 for x in range(1, 20)]
    known = [slice(None) if M is None or not (M[:, k] > 0).any() else M[:, k] > 0 for k in range(len(LABELS))]
    return [max(grid, key=lambda t: _f1(probs[known[k], k] >= t, Y[known[k], k] > 0)) for k in range(len(LABELS))]


def evaluate(model, val, vocab, thresholds=None):
    probs, cols = predict(model, val, vocab)
    Y = torch.tensor([it["y"] for it in val])
    M = label_mask(val)
    thr = thresholds or [0.5] * len(LABELS)
    report = {"macro_f1": macro_f1(probs, Y, thr, M)}
    for src in sorted({it["src"] for it in val}):
        idx = torch.tensor([i for i, it in enumerate(val) if it["src"] == src])
        if Y[idx, :len(EMOTIONS)].sum() > 0:  # neutral-only sources have no emotion F1
            report[f"f1_{src}"] = macro_f1(probs[idx], Y[idx], thr, M[idx])
    neutral = [i for i, it in enumerate(val) if it["y"][LABELS.index("neutral")] and sum(it["y"]) == 1]
    if neutral:  # how often plain neutral text is mistaken for an emotion
        idx = torch.tensor(neutral)
        false = (probs[idx, :len(EMOTIONS)] >= 0.5).any(-1).float()
        report["false_emotion_on_neutral"] = false.mean().item()
        for lang in ("en", "fi"):  # the same per language: the bias the colours must not have
            mine = torch.tensor([val[i].get("lang") == lang for i in neutral])
            if mine.any():
                report[f"false_emotion_on_neutral_{lang}"] = false[mine].mean().item()
    with_col = [i for i, it in enumerate(val) if it["col"] is not None]
    if with_col:
        idx = torch.tensor(with_col)
        target = torch.tensor([val[i]["col"] for i in with_col]).argmax(-1)
        report["colour_top1"] = (cols[idx].argmax(-1) == target).float().mean().item()
    return report, probs, Y, M


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------

def pretrain(model, vocab, books, extra_texts, steps: int, batch: int = 64, lr: float = 5e-4,
             state=None, checkpoint=None, resume_every: int = 250):
    """Masked-group language modelling: hide whole 5-word leaf lists and predict their words.

    Words outside the vocabulary of guessable words are hidden too but not scored.
    """
    print(f"[pretrain] {steps} steps, batch {batch}" + (f", resuming after step {state['step']}" if state else ""))
    progress = Progress("pretrain", steps, model, vocab, resumed=state is not None)
    corpus = [w for w in map(_cells.tokenize, books + [" ".join(extra_texts)]) if len(w) > WINDOW]
    weights = [len(b) for b in corpus]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    start = 0
    if state:
        _restore(state, model, opt)
        start = state["step"] + 1
    model.train()
    for step in range(start, steps):
        rows = []
        for src in random.choices(corpus, weights, k=batch):
            n = WINDOW if random.random() < 0.7 else random.randint(8, WINDOW)
            i = random.randrange(0, len(src) - n)
            rows.append(src[i:i + n])
        ids = vocab.batch(rows, WINDOW)
        targets = torch.tensor([[vocab.target(w) for w in r] + [PAD] * (WINDOW - len(r)) for r in rows])
        group_mask = torch.rand(batch, WINDOW // BRANCH) < 0.12
        hidden = group_mask.repeat_interleave(BRANCH, 1) | (torch.rand(batch, WINDOW) < 0.04)
        hidden &= targets != PAD
        scored = hidden & (targets != UNK)
        if scored.any():
            h, _ = model.encoder(ids.masked_fill(hidden.unsqueeze(-1), PAD)
                                 + hidden.unsqueeze(-1) * torch.tensor(Vocab.MASK_ROW))
            loss = F.cross_entropy(model.lm_head(h[scored]), targets[scored])
            _optimise(opt, model, loss, _lr(step, steps, lr))
            progress.step(step, loss=loss.item())
        if checkpoint and (step + 1) % resume_every == 0 and step + 1 < steps:
            checkpoint(resume_point("pretrain", step, model, opt))


def sft(model, vocab, train, val, epochs: int, batch: int = 64, lr: float = 3e-4,
        state=None, checkpoint=None, resume_every: int = 250):
    """Supervised: multi-label emotions (BCE) plus lexicon colour distribution (cross-entropy).

    Keeps the epoch with the best validation macro-F1.
    """
    print(f"[sft] {len(train)} train / {len(val)} val examples, {epochs} epochs"
          + (f", resuming after step {state['step']}" if state else ""))
    Y, M = torch.tensor([it["y"] for it in train]), label_mask(train)
    pos = (Y * M).sum(0).clamp(min=1)
    pos_weight = ((M.sum(0) - pos) / pos).clamp(min=0).sqrt().clamp(1, 10)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    per_epoch = math.ceil(len(train) / batch)
    total = epochs * per_epoch
    progress = Progress("sft", total, model, vocab, resumed=state is not None)
    step, best, best_state, first_epoch = 0, -1.0, None, 0
    if state:
        _restore(state, model, opt)
        step, best, best_state, first_epoch = state["step"], state["best"], state["best_state"], state["epoch"]
    for ep in range(first_epoch, epochs):
        if state and ep == state["epoch"]:
            plan, first = state["plan"], state["index"]
        else:
            plan, first = plan_batches(train, batch, True), 0
        model.train()
        for b in range(first, len(plan)):
            ids, y, col, has_col, m = make_batch(train, plan[b], vocab, augment=True)
            emo, c = model(ids)
            bce = F.binary_cross_entropy_with_logits(emo, y, pos_weight=pos_weight, reduction="none")
            loss = (bce * m).sum() / m.sum().clamp(min=1)          # unknown labels: no loss
            if has_col.any():
                loss = loss + (-(col[has_col] * c[has_col].log_softmax(-1)).sum(-1)).mean()
            _optimise(opt, model, loss, _lr(step, total, lr))
            progress.step(step, loss=loss.item())
            step += 1
            if checkpoint and step % resume_every == 0 and b + 1 < len(plan):
                checkpoint(resume_point("sft", step, model, opt, epoch=ep, index=b + 1, plan=plan,
                                        best=best, best_state=best_state))
        report, *_ = evaluate(model, val, vocab)
        progress.validation(step, report)
        if report["macro_f1"] > best:
            best, best_state = report["macro_f1"], copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return best


def _bernoulli_kl(p, q, eps=1e-6):
    p, q = p.clamp(eps, 1 - eps), q.clamp(eps, 1 - eps)
    return (p * (p / q).log() + (1 - p) * ((1 - p) / (1 - q)).log()).sum(-1)


def rl(model, vocab, train, val, steps: int, batch: int = 64, lr: float = 2e-5,
       kl_coef: float = 0.05, colour_coef: float = 0.5, eval_every: int = 250,
       state=None, checkpoint=None, resume_every: int = 250):
    """REINFORCE with a KL leash to the SFT model.

    Actions per text: a Bernoulli draw for each of the 9 labels and one colour.
    Rewards: F1 between the drawn label set and the gold labels; for texts
    with lexicon colours, the lexicon weight of the drawn colour. Keeps the
    checkpoint with the best validation macro-F1 (possibly the starting one).
    """
    print(f"[rl] {steps} steps, batch {batch}, kl {kl_coef}"
          + (f", resuming after step {state['step']}" if state else ""))
    ref = copy.deepcopy(model).eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    progress = Progress("rl", steps, model, vocab, resumed=state is not None)
    if state:
        ref.load_state_dict(state["ref_state"])
        _restore(state, model, opt)
        start, best_f1, best_state = state["step"] + 1, state["best_f1"], state["best_state"]
    else:
        report, *_ = evaluate(model, val, vocab)
        progress.validation(0, report)
        start, best_f1, best_state = 0, report["macro_f1"], copy.deepcopy(model.state_dict())
    stream = endless_batches(train, vocab, batch)
    for step in range(start, steps):
        ids, y, col, has_col, m = next(stream)
        model.train()
        emo, c = model(ids)
        probs = emo.sigmoid()
        act = torch.bernoulli(probs.detach())
        logp_e = ((act * F.logsigmoid(emo) + (1 - act) * F.logsigmoid(-emo)) * m).sum(-1)
        r_e = 2 * (act * y * m).sum(-1) / ((act * m).sum(-1) + (y * m).sum(-1)).clamp(min=1)
        dist = torch.distributions.Categorical(logits=c)
        pick = dist.sample()
        r_c = col.gather(1, pick[:, None]).squeeze(1)
        adv_e = r_e - r_e.mean()
        baseline_c = r_c[has_col].mean() if has_col.any() else 0.0
        adv_c = torch.where(has_col, r_c - baseline_c, torch.zeros_like(r_c))
        with torch.no_grad():
            ref_e, ref_c = ref(ids)
        kl = _bernoulli_kl(probs, ref_e.sigmoid()) + F.kl_div(
            ref_c.log_softmax(-1), c.log_softmax(-1), log_target=True, reduction="none").sum(-1)
        loss = (-(adv_e * logp_e) - colour_coef * adv_c * dist.log_prob(pick) + kl_coef * kl).mean()
        _optimise(opt, model, loss)
        progress.step(step, loss=loss.item(), reward_emotion=r_e.mean().item(),
                      reward_colour=r_c[has_col].mean().item() if has_col.any() else None,
                      kl=kl.mean().item())
        if (step + 1) % eval_every == 0 or step == steps - 1:
            report, *_ = evaluate(model, val, vocab)
            progress.validation(step + 1, report)
            if report["macro_f1"] > best_f1:
                best_f1, best_state = report["macro_f1"], copy.deepcopy(model.state_dict())
        if checkpoint and (step + 1) % resume_every == 0 and step + 1 < steps:
            checkpoint(resume_point("rl", step, model, opt, best_f1=best_f1, best_state=best_state,
                                    ref_state=copy.deepcopy(ref.state_dict())))
    model.load_state_dict(best_state)
    return best_f1


# ---------------------------------------------------------------------------
# Full run
# ---------------------------------------------------------------------------

def _model_from(point: dict):
    vocab = Vocab(point["vocab"], point["words"])
    model = EmotionColourModel(**point["config"])
    model.load_state_dict(point["model"])
    return model, vocab


def run(start: str = "pretrain", pretrain_steps: int = 3000, sft_epochs: int = 3, rl_steps: int = 1000,
        dim: int = 192, layers: int = 4, heads: int = 4, threads: int = 0, seed: int = 0,
        limit: int | None = None, resume: bool = False, neutral_per_source: int = 6000,
        balance: bool = True, licence: str = "commercial", neutral_sentences: int = 8000,
        pictures: bool = False, pretrained: str | None = None):
    """Train from `start` ("pretrain", "sft" or "rl") to the final checkpoint.

    Later stages reuse the checkpoint the previous stage saved in MODEL_DIR.
    `limit` trains on a small subset (quick end-to-end checks).
    `resume` continues an interrupted run from models/resume.pt with that run's settings.
    `licence` "commercial" (default) trains only on commercially usable data, with colours
    from the emotion labels; "research" adds dair-ai/emotion and the NRC lexicons, whose
    terms forbid commercial use. Every checkpoint records the sources and what they allow.
    `pictures` also trains on the faces the licence allows (a research model).
    `pretrained` starts the emotion stages from that pretraining checkpoint (start="sft"), so
    two models can share one pretraining; the vocabulary then comes from it.
    """
    settings = dict(start=start, pretrain_steps=pretrain_steps, sft_epochs=sft_epochs,
                    rl_steps=rl_steps, dim=dim, layers=layers, heads=heads, threads=threads,
                    seed=seed, limit=limit, neutral_per_source=neutral_per_source, balance=balance,
                    licence=licence, neutral_sentences=neutral_sentences, pictures=pictures,
                    pretrained=pretrained)
    point = None
    if resume:
        if not RESUME.exists():
            raise FileNotFoundError(f"nothing to resume: {RESUME} does not exist")
        point = torch.load(RESUME, map_location="cpu", weights_only=True)
        settings = point["settings"]
        print(f"resuming {point['stage']} after step {point['step']} with the original settings")
    s = settings
    random.seed(s["seed"])
    torch.manual_seed(s["seed"])
    torch.set_num_threads(s["threads"] or os.cpu_count())
    mode = s.get("licence", "research")
    sources = LICENCE_SOURCES[mode]
    terms = {"licence_mode": mode, "sources": describe(sources), "commercial_use": commercial_use(sources)}
    print(f"licence mode {mode}: {', '.join(sources)} -> commercial use "
          f"{'allowed' if terms['commercial_use'] else 'NOT allowed'}")
    lex = ColourLexicon() if mode == "research" else None
    train, val = build_datasets(lex, s["limit"], s.get("neutral_per_source", 0), s.get("balance", False), mode,
                                s.get("neutral_sentences", 0), s.get("pictures", False))
    texts = [it["text"] for it in train if "text" in it]
    print(f"data: {len(train)} train ({len(train) - len(texts)} faces), {len(val)} val; "
          f"{sum(it['col'] is not None for it in train)} train items have colour targets")
    books = lambda: load_books(public_domain_only=mode == "commercial")  # noqa: E731
    SNAPSHOT_TERMS.clear()
    SNAPSHOT_TERMS.update(terms)

    pre_path, sft_path = MODEL_DIR / "pretrain.pt", MODEL_DIR / "sft.pt"
    if point:
        trim_metrics(point["stage"], point["step"])
    else:
        METRICS.unlink(missing_ok=True)
        RESUME.unlink(missing_ok=True)
    log_metric(event="run", resumed=bool(point), pid=os.getpid(), **settings)

    holder = {}  # the model/vocab being trained, for the checkpoint callback

    def checkpoint(p: dict):
        atomic_save({"format": FORMAT, "settings": settings, "config": holder["model"].config,
                     "vocab": holder["vocab"].itos[len(SPECIALS):],
                     "words": holder["vocab"].words[len(SPECIALS):], **p}, RESUME)

    first = point["stage"] if point else s["start"]
    resume_at = lambda stage: point if point and point["stage"] == stage else None  # noqa: E731

    if first == "pretrain":
        if point:
            model, vocab = _model_from(point)
        else:
            vocab = Vocab.build(books() + texts, max_chars=3000, max_words=24000)
            model = EmotionColourModel(len(vocab), len(vocab.words), d=s["dim"], layers=s["layers"],
                                       heads=s["heads"], pictures=s.get("pictures", False))
        holder.update(model=model, vocab=vocab)
        print(f"model: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters, "
              f"{len(vocab)} characters, {len(vocab.words)} guessable words")
        pretrain(model, vocab, books(), texts, s["pretrain_steps"],
                 state=resume_at("pretrain"), checkpoint=checkpoint)
        save(model, vocab, pre_path, extra={"stage": "pretrain", "step": s["pretrain_steps"], **terms})
    else:
        start_from = Path(s["pretrained"]) if s.get("pretrained") and first == "sft" else (
            sft_path if first == "rl" else pre_path)
        model, vocab = _model_from(point) if point else load(start_from)[:2]
        if s.get("pictures") and not model.pictures:
            model.add_pictures()                  # a words-only pretraining learns to read faces
        holder.update(model=model, vocab=vocab)

    if first in ("pretrain", "sft"):
        sft(model, vocab, train, val, s["sft_epochs"], state=resume_at("sft"), checkpoint=checkpoint)
        save(model, vocab, sft_path, extra={"stage": "sft", **terms})
    if s["rl_steps"]:
        rl(model, vocab, train, val, s["rl_steps"], state=resume_at("rl"), checkpoint=checkpoint)

    report, probs, Y, M = evaluate(model, val, vocab)
    thr = tune_thresholds(probs, Y, M)
    tuned = macro_f1(probs, Y, thr, M)
    print(f"final val {json.dumps(_rounded(report, 3))}; macro_f1 with tuned thresholds {tuned:.3f}")
    save(model, vocab, FINAL, thr, {"stage": "final", "val": report, "val_tuned_f1": tuned,
                                    "settings": settings, **terms})
    log_metric(stage="final", event="done", val_tuned_f1=round(tuned, 4), **_rounded(report))
    RESUME.unlink(missing_ok=True)
