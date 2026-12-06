"""The viewer demo's export (scripts/export_viewer_demo.py), with a stand-in for the model."""
import importlib.util
import json
import random
import tempfile
import unittest
from pathlib import Path


from unikoodi.unit import Unit, UnitWriter

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("export_viewer_demo", ROOT / "scripts" / "export_viewer_demo.py")
demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo)


class FakeReadings:
    def __init__(self, unit, layers):
        self.depth, self.cells = unit.depth(), unit.cells
        rng = random.Random(len(self.cells))   # no numpy: the core tests run without it
        self.emo = {layers: [[[rng.random() for _ in range(9)] for _ in range(5 ** level)]
                             for level in range(self.depth)]}


class FakeColourer:
    layers = 3

    def readings(self, unit, layers=None):
        return FakeReadings(unit, layers)


class ExportTest(unittest.TestCase):
    def test_language_and_url(self):
        self.assertEqual(demo.wiki_language(Path("simplewiki.unit")), ("en", "simple"))
        self.assertEqual(demo.wiki_language(Path("fiwiki-003.unit")), ("fi", "fi"))
        self.assertEqual(demo.article_url("fi", "Moon landing"), "https://fi.wikipedia.org/wiki/Moon_landing")
        self.assertEqual(demo.slug("Äiti & isä!"), "äiti-isä")

    def test_cut_keeps_whole_sentences(self):
        text = "One two three. " * 50
        cut, truncated = demo.cut(text, 40)
        self.assertTrue(truncated)
        self.assertTrue(cut.endswith("."))
        self.assertLessEqual(len(Unit(cut).cells), 40)
        self.assertEqual(demo.cut("short text", 40), ("short text", False))

    def test_choose_titles_then_random(self):
        index = [{"title": t, "length": 5000} for t in ["Love", "List of cats", "Sauna", "War", "Dog"]]
        got = demo.choose(index, ["sauna", "Missing"], 2, random.Random(1), 3000)
        self.assertEqual(got[0], 2)
        self.assertNotIn(1, got)            # lists are skipped
        self.assertEqual(len(got), 3)

    def test_article_shape(self):
        text = "The war took everything I loved. " * 30
        art = demo.export_article(FakeColourer(), "War", text, "en", "simple", 5 ** 6)
        self.assertEqual(len(art["emo"]), art["depth"])
        for level, row in enumerate(art["emo"]):
            self.assertEqual(len(row), 5 ** level * 9)
            self.assertTrue(all(0 <= v <= 1000 for v in row))
        self.assertEqual("".join(c for c in art["cells"] if c), text.strip())
        self.assertIn(art["summary"]["emotion"], demo.LABELS)
        json.dumps(art)                        # plain JSON

    def test_reads_a_digested_wiki(self):
        from unikoodi.corpus.reading import iter_articles
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "simplewiki.unit"
            texts = {"Love": "Love is a feeling. " * 40, "Sauna": "A sauna is hot. " * 40}
            entries, pos = [], 0
            with UnitWriter(path) as w:
                for title, body in texts.items():
                    w.write(body + "\n\n\n")
                    entries.append({"title": title, "start": pos, "length": len(body)})
                    pos += len(body) + 3
            path.with_suffix(".index.jsonl").write_text("".join(json.dumps(e) + "\n" for e in entries))
            index = demo.load_index(path)
            wanted = demo.choose(index, ["Sauna"], 0, random.Random(0), 100)
            got = list(iter_articles(path, set(wanted)))
            self.assertEqual(got[0][0]["title"], "Sauna")
            self.assertTrue(got[0][1].startswith("A sauna is hot."))


if __name__ == "__main__":
    unittest.main()
