"""Training stages resume exactly where they stopped (tiny model, synthetic data)."""
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    import torch
except ImportError:  # the [emotion] extra is not installed
    raise unittest.SkipTest("needs the [emotion] extra") from None

import unikoodi.emotion.train as T
from unikoodi.emotion.config import COLOURS, LABELS
from unikoodi.emotion.model import EmotionColourModel, Vocab

WORDS = "war love pain joy fear calm storm light dark hope".split()


class Interrupted(Exception):
    pass


def items(n, seed):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        text = " ".join(rng.choice(WORDS) for _ in range(rng.randint(2, 30)))
        y = [float(rng.random() < 0.3) for _ in LABELS]
        col = None
        if rng.random() < 0.6:
            w = [rng.random() for _ in COLOURS]
            col = [x / sum(w) for x in w]
        out.append({"text": text, "y": y, "src": rng.choice(["a", "b"]), "col": col})
    return out


VOCAB = Vocab(sorted(set(" ".join(WORDS))), WORDS[:6] + [" "])  # some words unguessable
BOOKS = [" ".join(WORDS * 40)]


def tiny(seed):
    torch.manual_seed(seed)
    return EmotionColourModel(len(VOCAB), len(VOCAB.words), d=16, layers=1, heads=2)


def interrupt_on(call: int, saved: list):
    """Checkpoint callback that keeps the resume point and stops training at the `call`-th one."""
    def checkpoint(point):
        saved.append(point)
        if len(saved) == call:
            raise Interrupted
    return checkpoint


def same_weights(a, b) -> bool:
    return all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))


class ResumeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.patches = [mock.patch.object(T, name, d / file) for name, file in
                        [("METRICS", "metrics.jsonl"), ("LIVE", "live.pt"), ("RESUME", "resume.pt")]]
        for p in self.patches:
            p.start()
        self.train, self.val = items(40, 1), items(10, 2)

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def seeded(self, seed=7):
        random.seed(seed)
        torch.manual_seed(seed)

    def test_pretrain_resumes_exactly(self):
        self.seeded()
        whole = tiny(0)
        T.pretrain(whole, VOCAB, BOOKS, [], steps=12, batch=4)

        self.seeded()
        part, saved = tiny(0), []
        with self.assertRaises(Interrupted):
            T.pretrain(part, VOCAB, BOOKS, [], steps=12, batch=4,
                       checkpoint=interrupt_on(1, saved), resume_every=5)
        resumed = tiny(123)  # different starting weights: everything must come from the resume point
        self.seeded(999)     # different global RNG: likewise
        T.pretrain(resumed, VOCAB, BOOKS, [], steps=12, batch=4, state=saved[0])
        self.assertTrue(same_weights(whole, resumed))

    def test_sft_resumes_exactly_mid_epoch_with_best_so_far(self):
        # 40 items, batch 4 -> 10 batches per epoch; checkpoints every 3 steps.
        self.seeded()
        whole = tiny(0)
        best_whole = T.sft(whole, VOCAB, self.train, self.val, epochs=2, batch=4)

        self.seeded()
        part, saved = tiny(0), []
        with self.assertRaises(Interrupted):
            T.sft(part, VOCAB, self.train, self.val, epochs=2, batch=4,
                  checkpoint=interrupt_on(4, saved), resume_every=3)
        point = saved[-1]
        self.assertEqual(point["epoch"], 1)          # interrupted in the second epoch
        self.assertIsNotNone(point["best_state"])    # carrying epoch 1's best model
        resumed = tiny(123)
        self.seeded(999)
        best_resumed = T.sft(resumed, VOCAB, self.train, self.val, epochs=2, batch=4, state=point)
        self.assertEqual(best_whole, best_resumed)
        self.assertTrue(same_weights(whole, resumed))

    def test_rl_resumes_and_finishes(self):
        self.seeded()
        model, saved = tiny(0), []
        with self.assertRaises(Interrupted):
            T.rl(model, VOCAB, self.train, self.val, steps=8, batch=4, eval_every=4,
                 checkpoint=interrupt_on(1, saved), resume_every=3)
        point = saved[0]
        self.assertEqual(point["step"], 2)
        resumed = tiny(123)
        best = T.rl(resumed, VOCAB, self.train, self.val, steps=8, batch=4, eval_every=4, state=point)
        self.assertGreaterEqual(best, point["best_f1"])

    def test_trim_metrics_drops_events_after_resume_point(self):
        events = [{"event": "run"}, {"stage": "pretrain", "event": "begin", "total": 10},
                  {"stage": "pretrain", "step": 5}, {"stage": "pretrain", "step": 9},
                  {"stage": "sft", "step": 0}, {"stage": "final", "event": "done"}]
        T.METRICS.write_text("".join(json.dumps(e) + "\n" for e in events))
        T.trim_metrics("pretrain", 5)
        kept = [json.loads(line) for line in T.METRICS.read_text().splitlines()]
        self.assertEqual(kept, events[:3])


if __name__ == "__main__":
    unittest.main()


class FaceTests(unittest.TestCase):
    def test_faces_and_texts_train_together(self):
        import numpy as np

        from unikoodi.emotion import faces
        torch.set_num_threads(1)
        rng = np.random.default_rng(0)
        train = items(20, 3) + [{"face": rng.integers(0, 255, (48, 48), dtype=np.uint8), "y": [0.0] * 8 + [1.0],
                                 "src": "fer2013", "lang": "faces", "col": None, "m": faces.FACE_MASK}
                                for _ in range(12)]
        groups = T.plan_batches(train, 8, True)
        self.assertTrue(all(len({"face" in train[j] for j in g}) == 1 for g in groups))  # one kind per batch
        model = tiny(1)
        model.add_pictures()
        with tempfile.TemporaryDirectory() as d, mock.patch.object(T, "METRICS", Path(d) / "m.jsonl"), \
                mock.patch.object(T, "LIVE", Path(d) / "live.pt"):
            T.sft(model, VOCAB, train, train[:4] + train[-4:], 1, batch=8)
        probs, _ = T.predict(model, train[-4:], VOCAB)
        self.assertEqual(tuple(probs.shape), (4, len(LABELS)))

    def test_face_tokens_follow_picture_paths(self):
        import numpy as np

        from unikoodi.emotion import faces
        from unikoodi.unit import Unit
        img = np.zeros((125, 125), np.uint8)
        img[87, 31] = 255                                  # row 87, column 31
        index = int(faces.tokens(img[None]).reshape(-1).argmax())
        y, x = [int(d) for d in np.base_repr(87, 5).zfill(3)], [int(d) for d in np.base_repr(31, 5).zfill(3)]
        self.assertEqual(Unit.path_at(index, 6), (y[0], x[0], y[1], x[1], y[2], x[2]))
