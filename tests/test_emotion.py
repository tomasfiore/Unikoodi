"""Model and analysis checks with a small random model (no datasets or training needed)."""
import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError:  # the [emotion] extra is not installed
    raise unittest.SkipTest("needs the [emotion] extra") from None

from unikoodi.emotion.analyse import UnitColourer
from unikoodi.emotion.config import COLOURS, LABELS, WINDOW
from unikoodi.emotion.model import MAX_WORD, EmotionColourModel, Vocab, load, save, unit_windows, word_unit
from unikoodi.unit import Unit

TEXTS = ["", "hi", "I love you so much, but the war took everything.", "x " * 62 + "x", "y " * 63,
         "Sota vei kaiken. " * 20, "a" * 40 + " short"]


def tiny_colourer(tmp: Path) -> UnitColourer:
    torch.manual_seed(0)
    vocab = Vocab(sorted(set("".join(TEXTS) + "abcdefghijklmnopqrstuvwxyz ,.")), ["love", "war", " ", "."])
    model = EmotionColourModel(len(vocab), len(vocab.words), d=32, layers=2, heads=2)
    path = tmp / "tiny.pt"
    save(model, vocab, path, extra={"stage": "test"}, quiet=True)
    return UnitColourer(path)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.colourer = tiny_colourer(Path(cls.tmp.name))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_checkpoint_round_trip_is_weights_only(self):
        model, vocab, thr, extra = load(Path(self.tmp.name) / "tiny.pt")
        self.assertEqual(extra["stage"], "test")
        self.assertEqual(len(thr), len(LABELS))
        for a, b in zip(model.state_dict().values(), self.colourer.model.state_dict().values()):
            self.assertTrue(torch.equal(a, b))

    def test_unit_windows_cover_text(self):
        for text in TEXTS:
            u = Unit(text)  # the model reads words
            windows = unit_windows(u)
            self.assertEqual("".join("".join(w) for _, _, w in windows), text)
            for prefix, start, _ in windows:
                self.assertEqual(len(prefix), max(0, u.depth() - 3))
                if prefix:
                    self.assertEqual(u.span(prefix), (start, WINDOW))

    def test_tree_mirrors_unit(self):
        for text in TEXTS:
            u = Unit(text)
            tree = self.colourer.analyse(u)
            self.assertEqual(tree["words"], len(u))
            shape = self.colourer.colour_tree(u)

            def same_shape(a, b):
                if not isinstance(b, list):  # a word, or None for padding
                    self.assertRegex(a, r"^#[0-9A-F]{8}$")
                    return
                self.assertEqual(len(a), len(b))
                for x, y in zip(a, b):
                    same_shape(x, y)

            same_shape(shape, u.to_nested())

            def check(node, u=u):  # trees follow the word Unit
                start, size = u.span(tuple(node["path"]))
                self.assertEqual(node["text"], "".join(u.cells[start:start + size]))
                self.assertEqual(set(node["emotions"]), set(LABELS))
                self.assertLessEqual(len(node["palette"]), len(COLOURS))
                for k in node.get("children", []):
                    check(k, u)

            check(tree)

    def test_layers_match_single_layer_analysis(self):
        u = Unit(TEXTS[2])
        trees = self.colourer.analyse_layers(u, focus=False, guesses=False)
        self.assertEqual(len(trees), self.colourer.layers + 1)
        for k, tree in enumerate(trees):
            self.assertEqual(tree, self.colourer.analyse(u, layer=k))

    def test_root_matches_forward(self):
        for text in TEXTS[1:4]:
            u = Unit(text)
            tree = self.colourer.analyse(u)
            ids = self.colourer.vocab.batch([text], WINDOW)
            with torch.no_grad():
                emo, _ = self.colourer.model(ids)
            for k, label in enumerate(LABELS):
                self.assertAlmostEqual(tree["emotions"][label], emo[0, k].sigmoid().item(), places=3)

    def test_focus_and_guesses(self):
        u = Unit(TEXTS[2])
        tree = self.colourer.analyse(u, focus=True, guesses=True)
        cells = []

        def walk(n):
            if "cells" in n:
                cells.extend(n["cells"])
            else:
                for k in n["children"]:
                    walk(k)

        walk(tree)
        real = [c for c in cells if not c["pad"]]
        self.assertEqual("".join(c["word"] for c in real), TEXTS[2])
        self.assertTrue(all(0 <= c["focus"] <= 1 for c in real))
        self.assertAlmostEqual(max(c["focus"] for c in real), 1.0, places=3)
        self.assertTrue(all("guess" in c for c in real))
        self.assertTrue(all(c["guess"] in self.colourer.vocab.words for c in real))

    def test_colour_is_the_strongest_emotions_colour(self):
        from unikoodi.emotion.config import EMOTION_COLOURS
        tree = self.colourer.analyse(Unit(TEXTS[2]))

        def check(node):
            strongest = max(node["emotions"], key=node["emotions"].get)
            name, hexcode = EMOTION_COLOURS[strongest]
            self.assertEqual((node["emotion"], node["colour_name"]), (strongest, name))
            self.assertEqual(node["colour"][:7], hexcode.upper())
            for k in node.get("children", []):
                check(k)

        check(tree)

    def test_long_unit_aggregates_children(self):
        u = Unit("joy " * 200)  # 400 words: depth 4, four windows hold words
        tree = self.colourer.analyse(u)
        kids = tree["children"]
        self.assertEqual([k["words"] for k in kids], [125, 125, 125, 25, 0])
        weighted = sum(k["emotions"]["joy"] * k["words"] for k in kids) / 400
        self.assertAlmostEqual(tree["emotions"]["joy"], weighted, places=3)
        self.assertEqual(kids[4]["intensity"], 0.0)


class VocabTests(unittest.TestCase):
    def test_rows_spell_words_and_hash_them(self):
        v = Vocab("abcdefghijklmnopqrstuvwxyz", ["the"])
        row = v.row("cat")
        self.assertEqual(len(row), MAX_WORD + 1)
        self.assertEqual(row[:4], [v.stoi["c"], v.stoi["a"], v.stoi["t"], 0])
        self.assertGreaterEqual(row[-1], 2)                       # 0 = padding, 1 = mask
        long = v.row("a" * 12 + "b" * 10 + "wxyz")
        self.assertEqual(long[12:MAX_WORD], [v.stoi[c] for c in "wxyz"])  # keeps the ending
        self.assertEqual(v.target("the"), 3)
        self.assertEqual(v.target("cat"), 1)                      # not guessable: UNK
        b = v.batch(["the cat", "a"])
        self.assertEqual(tuple(b.shape), (2, 25, MAX_WORD + 1))   # one 25-word branch
        self.assertTrue((b[1, 1:, -1] == 0).all())

    def test_word_unit_reads_cells_as_words(self):
        self.assertEqual(word_unit("hi there").cells, ("hi", " ", "there"))
        typed = Unit.from_values(["K", True, 3, None, "x"])
        self.assertEqual(word_unit(typed).cells[:3], ("K", "\ue011", "\ue003"))


class EmotionColourTargetTests(unittest.TestCase):
    def test_colours_follow_emotions(self):
        from unikoodi.emotion.config import COLOUR_NAMES, EMOTION_SLOTS
        from unikoodi.emotion.data import emotion_colour_target, labels_vector
        anger = emotion_colour_target(labels_vector(["anger"]))
        self.assertEqual(COLOUR_NAMES[anger.index(1.0)], "red")
        mixed = emotion_colour_target(labels_vector(["joy", "trust"]))
        self.assertAlmostEqual(mixed[COLOUR_NAMES.index("yellow")], 0.5)
        self.assertAlmostEqual(mixed[COLOUR_NAMES.index("green")], 0.5)
        self.assertEqual(len(set(EMOTION_SLOTS.values())), len(EMOTION_SLOTS))  # one output each

    def test_palette_shows_emotion_colours(self):
        from unikoodi.emotion.config import COLOUR_NAMES, COLOURS, EMOTION_COLOURS, EMOTION_SLOTS, palette
        shown = palette("commercial")
        self.assertEqual(len(shown), len(COLOURS))
        for emotion, slot in EMOTION_SLOTS.items():
            self.assertEqual(shown[COLOUR_NAMES.index(slot)], EMOTION_COLOURS[emotion])
        self.assertEqual(shown[COLOUR_NAMES.index("black")], ("dark red", "#8B0000"))      # fear
        self.assertEqual(shown[COLOUR_NAMES.index("orange")], ("violet", "#8F00FF"))      # anticipation
        self.assertEqual(len({name for name, _ in shown}), len(shown))                     # names stay unique
        self.assertEqual(palette("research"), [(n, COLOURS[n]) for n in COLOUR_NAMES])   # real NRC colours
        self.assertEqual(palette(None), palette("research"))


if __name__ == "__main__":
    unittest.main()


class BalanceTests(unittest.TestCase):
    def test_sentences_keeps_short_whole_sentences(self):
        from unikoodi.emotion.data import sentences
        text = "Helsinki on pääkaupunki. Se perustettiin 1550.\n* list item.\n" + "x" * 200 + "."
        self.assertEqual(sentences(text), ["Helsinki on pääkaupunki.", "Se perustettiin 1550."])

    def test_balance_languages_boosts_rare_finnish_emotions(self):
        from unikoodi.emotion.data import balance_languages, labels_vector

        def item(lang, label):
            return {"text": label, "y": labels_vector([label]), "lang": lang}
        train = ([item("en", "joy")] * 50 + [item("en", "neutral")] * 50
                 + [item("fi", "joy")] * 5 + [item("fi", "neutral")] * 45)
        out = balance_languages(train, cap=5)
        fi = [it for it in out if it["lang"] == "fi"]
        joy = sum(it["text"] == "joy" for it in fi)
        self.assertEqual(sum(it["lang"] == "en" for it in out), 100)    # English untouched
        self.assertEqual(sum(it["text"] == "neutral" for it in fi), 90)  # 45 x language ratio 2
        self.assertEqual(joy, 25)                                         # 5 x cap
        self.assertGreater(joy / len(fi), 5 / 50)


class LabelMaskTests(unittest.TestCase):
    def test_unannotated_labels_are_ignored(self):
        import torch

        from unikoodi.emotion.config import EMOTIONS
        from unikoodi.emotion.train import label_mask, macro_f1

        n = len(LABELS)
        trust = LABELS.index("trust")
        full, partial = [1.0] * n, [1.0 if k != trust else 0.0 for k in range(n)]
        items = [{"y": [0.0] * n, "m": partial}, {"y": [0.0] * n}]
        M = label_mask(items)
        self.assertEqual(M[0].tolist(), partial)
        self.assertEqual(M[1].tolist(), full)                          # no mask: every label known
        Y = torch.zeros(2, n)
        Y[1, trust] = 1                                               # the second item shows trust
        probs = torch.zeros(2, n)
        probs[:, trust] = 1                     # trust predicted on both, the first not annotated
        thr = [0.5] * n
        one = 1 / len(EMOTIONS)                                       # one emotion scored perfectly
        self.assertAlmostEqual(macro_f1(probs, Y, thr, M), one)       # no false alarm counted
        self.assertAlmostEqual(macro_f1(probs, Y, thr), one * 2 / 3)  # unmasked: the first is one
        self.assertEqual(len(EMOTIONS), 8)
