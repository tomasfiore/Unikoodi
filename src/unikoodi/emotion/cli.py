"""unikoodi emotion — train the emotion -> colour model and read texts with it.

Pipeline
--------
1. pretrain  A small character transformer learns language from library/books by
             filling in hidden 5-character groups (one leaf list of a Unit).
2. sft       Supervised training on XED (en+fi), GoEmotions and dair-ai/emotion,
             mapped to Plutchik's 8 emotions + neutral. A colour head, fed the
             predicted emotions, learns the NRC word-colour associations.
3. rl        REINFORCE fine-tuning rewarded by label F1 and lexicon colour agreement,
             kept close to the supervised model with a KL penalty.

Usage
-----
    unikoodi emotion train
    unikoodi emotion train --resume                       # after a crash, reboot or Ctrl-C
    unikoodi emotion train --limit 2000 --pretrain-steps 50 --sft-epochs 1 --rl-steps 50
    unikoodi emotion analyse "The war took everything I loved."
    unikoodi emotion analyse --file some.txt --html out.html

Set UNIKOODI_MODEL_DIR to train or analyse somewhere other than ./models.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..unit import Unit


def cmd_train(args):
    from .train import run
    run(start=args.start, pretrain_steps=args.pretrain_steps, sft_epochs=args.sft_epochs,
        rl_steps=args.rl_steps, dim=args.dim, layers=args.layers, heads=args.heads,
        threads=args.threads, seed=args.seed, limit=args.limit, resume=args.resume,
        neutral_per_source=args.neutral_per_source, balance=not args.no_balance, licence=args.licence,
        neutral_sentences=args.neutral_sentences, pictures=args.pictures, pretrained=args.pretrained)


def cmd_analyse(args):
    from .analyse import UnitColourer, render_html, render_text
    text = Path(args.file).read_text(encoding="utf-8") if args.file else args.text
    tree = UnitColourer(Path(args.model)).analyse(Unit(text))
    print(json.dumps(tree, ensure_ascii=False, indent=1) if args.json else render_text(tree, args.levels))
    if args.html:
        Path(args.html).write_text(render_html(tree), encoding="utf-8")
        print(f"wrote {args.html}")


def main(argv=None):
    from .config import FINAL
    ap = argparse.ArgumentParser(prog="unikoodi emotion", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="pretrain + supervised + reinforcement training")
    t.add_argument("--start", choices=["pretrain", "sft", "rl"], default="pretrain",
                   help="stage to start from (later stages reuse saved checkpoints)")
    t.add_argument("--pretrain-steps", type=int, default=3000)
    t.add_argument("--sft-epochs", type=int, default=3)
    t.add_argument("--rl-steps", type=int, default=1000)
    t.add_argument("--dim", type=int, default=192)
    t.add_argument("--layers", type=int, default=4)
    t.add_argument("--heads", type=int, default=4)
    t.add_argument("--threads", type=int, default=0, help="CPU threads (0 = all)")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--limit", type=int, help="train on this many examples (quick checks)")
    t.add_argument("--neutral-per-source", type=int, default=6000,
                   help="neutral prose openings per Wikipedia (Simple English, Finnish); 0 = none")
    t.add_argument("--neutral-sentences", type=int, default=8000,
                   help="short neutral Wikipedia sentences per language (0 = none)")
    t.add_argument("--no-balance", action="store_true",
                   help="don't repeat Finnish items to match English in size and emotion mix")
    t.add_argument("--licence", choices=["commercial", "research"], default="commercial",
                   help="commercial (default): only commercially usable data, colours from emotions; "
                        "research: adds dair-ai/emotion and the NRC lexicons (non-commercial terms)")
    t.add_argument("--pictures", action="store_true",
                   help="also learn faces (FER2013, AffectNet, RAF-DB): research licence only")
    t.add_argument("--pretrained", help="with --start sft: begin from this pretraining checkpoint")
    t.add_argument("--resume", action="store_true",
                   help="continue an interrupted run from models/resume.pt (its settings win)")
    t.set_defaults(func=cmd_train)
    a = sub.add_parser("analyse", help="colour a text by emotion")
    a.add_argument("text", nargs="?", default="")
    a.add_argument("--file")
    a.add_argument("--model", default=str(FINAL))
    a.add_argument("--levels", type=int, default=2, help="tree levels to print")
    a.add_argument("--json", action="store_true")
    a.add_argument("--html", help="also write a coloured HTML view")
    a.set_defaults(func=cmd_analyse)
    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
