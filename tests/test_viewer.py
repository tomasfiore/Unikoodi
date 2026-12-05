"""The viewer's server functions with a tiny random model and temporary files (no HTTP)."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    import torch  # noqa: F401
except ImportError:  # the [emotion] extra is not installed
    raise unittest.SkipTest("needs the [emotion] extra") from None

try:
    from .test_emotion import tiny_colourer  # python -m unittest tests.test_viewer
except ImportError:
    from test_emotion import tiny_colourer  # unittest discover -s tests
from unikoodi.cells import tokenize
from unikoodi.unit import Unit
from unikoodi.viewer import server as sv


class ViewerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        tiny_colourer(d)                                    # writes d / "tiny.pt"
        (d / "books").mkdir()
        self.patches = [mock.patch.object(sv, "MODEL_DIR", d), mock.patch.object(sv, "METRICS", d / "metrics.jsonl"),
                        mock.patch.object(sv, "BOOKS", d / "books"), mock.patch.object(sv, "CHESS", d / "chess"),
                        mock.patch.dict(sv.CHECKPOINTS, {"final": "tiny.pt"}, clear=True)]
        for p in self.patches:
            p.start()
        sv._models.clear()
        sv._book.clear()
        self.dir = d

    def tearDown(self):
        for p in self.patches:
            p.stop()
        sv._models.clear()
        sv._book.clear()
        self.tmp.cleanup()

    def test_analysis_arrays_match_the_tree(self):
        text = "I love you so much, but the war took everything. " * 4
        a = sv.analyse(text, "final")
        unit = Unit(text)
        self.assertEqual(a["cells"], list(unit.cells))
        self.assertEqual(a["depth"], unit.depth())
        c = sv._colourer("final")
        self.assertEqual(len(a["layers"]), c.layers + 1)
        for level, emo in enumerate(a["layers"][-1]["emo"]):
            self.assertEqual(len(emo), 5 ** level * len(a["labels"]))
            self.assertTrue(all(isinstance(v, int) and 0 <= v <= 1000 for v in emo))
        tree = c.analyse(unit)
        root = [v / 1000 for v in a["layers"][-1]["emo"][0]]
        for k, label in enumerate(a["labels"]):
            self.assertAlmostEqual(root[k], tree["emotions"][label], delta=0.001)
        child = [v / 1000 for v in a["layers"][-1]["emo"][1][9:18]]  # node 1 on level 1
        for k, label in enumerate(a["labels"]):
            self.assertAlmostEqual(child[k], tree["children"][1]["emotions"][label], delta=0.001)
        self.assertEqual(len(a["focus"]), len(unit))
        self.assertEqual(len(a["guesses"]), len(unit))     # a small Unit gets its guesses at once

    def test_unusable_checkpoint_is_reported_not_loaded_again(self):
        (self.dir / "old.pt").write_bytes(b"")
        with mock.patch.dict(sv.CHECKPOINTS, {"final": "tiny.pt", "old": "old.pt"}):
            with mock.patch.object(sv, "UnitColourer", side_effect=ValueError("a character model")) as load:
                sv._models.pop("old", None)
                first = sv.checkpoints()
                sv.checkpoints()
            old = next(c for c in first if c["name"] == "old")
            self.assertTrue(old["old"])
            self.assertEqual(sum(1 for call in load.call_args_list if "old.pt" in str(call)), 1)

    def test_status_sends_only_new_events(self):
        events = [{"event": "run", "pid": 0}, {"stage": "pretrain", "step": 0, "loss": 5.0}]
        sv.METRICS.write_text("".join(json.dumps(e) + "\n" for e in events))
        self.assertEqual(sv.status(0)["events"], events)
        self.assertEqual(sv.status(2)["events"], [])
        later = sv.status(1)
        self.assertEqual((later["events"], later["total"], later["reset"]), (events[1:], 2, False))
        self.assertTrue(sv.status(5)["reset"])                 # a new run: start over

    def test_book_parts_are_cubes_of_words(self):
        text = "Word, and another; " * 3000                     # 8 cells per repeat: 24 000 words
        Unit(text).save(self.dir / "books" / "long.unit", extra={"title": "Long"})
        books = sv.books()
        self.assertEqual((books[0]["parts"], books[0]["chars"]), (2, False))
        first, second = sv.book_part("long.unit", 0), sv.book_part("long.unit", 1)
        self.assertEqual(len(tokenize(first["text"])), sv.CUBE)
        self.assertEqual(first["text"] + second["text"], text)
        self.assertEqual(sv.book_part("long.unit", 9)["part"], 1)   # clamped to the last part
        with self.assertRaises(ValueError):
            sv.book_part("../books/long.unit/../../x.unit", 0)

    def test_chess_cells_are_one_character_each(self):
        (self.dir / "chess").mkdir()
        cells = ["K", ".", True, 3] * 5000
        Unit.from_values(cells).save(self.dir / "chess" / "pos.unit", extra={"title": "positions"})
        part = sv.book_part("chess/pos.unit", 1)
        self.assertTrue(part["chars"] and part["chess"])
        self.assertEqual(len(part["text"]), len(cells) - sv.CUBE)

    def test_text_limits(self):
        with self.assertRaises(ValueError):
            sv.analyse("", "final")
        with self.assertRaises(ValueError):
            sv.analyse("x " * 9000, "final")                    # 18 000 words: more than a cube
        with self.assertRaises(ValueError):
            sv.window_guesses("a b c", "final", 7)


if __name__ == "__main__":
    unittest.main()
