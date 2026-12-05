import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from unikoodi.corpus.reading import iter_articles
from unikoodi.corpus.sources import iter_tinystories
from unikoodi.corpus.text import book_text, clean_text, openings, repair_mojibake
from unikoodi.corpus.writers import DocumentWriter, digest_documents
from unikoodi.unit import Unit

try:
    import mwparserfromhell  # noqa: F401

    from unikoodi.corpus.text import clean_wikitext
    HAS_WIKI = True
except ImportError:  # the [corpus] extra is not installed
    HAS_WIKI = False


class CleanTextTests(unittest.TestCase):
    def test_normalises_and_tidies(self):
        self.assertEqual(clean_text("Café​  au\tlait\r\n\n\n\nok "), "Café au lait\n\nok")


@unittest.skipUnless(HAS_WIKI, "needs the [corpus] extra")
class CleanWikitextTests(unittest.TestCase):
    def test_strips_markup_but_keeps_prose(self):
        markup = """{{Infobox person|name=Alan}}
'''Alan Turing''' was an [[England|English]] [[mathematician]].<ref>Some book, p. 3</ref>
[[File:Turing.jpg|thumb|A photo of Turing]]
<!-- hidden note -->
== Early life ==
He was born in [[London]].{{citation needed}}
{| class="wikitable"
| cell || cell
|}
* He liked running.
[[Category:Mathematicians]]
[[fi:Alan Turing]]
== References ==
{{reflist}}
"""
        text = clean_wikitext(markup)
        self.assertTrue(text.startswith("Alan Turing was an English mathematician."))
        self.assertIn("\n\nEarly life\n\nHe was born in London.", text)
        self.assertIn("He liked running.", text)
        for junk in ("Infobox", "Some book", "photo", "hidden", "cell", "Category", "Mathematicians",
                     "fi:", "References", "'''", "[[", "{{", "*"):
            self.assertNotIn(junk, text)

    def test_drops_leftover_table_rows_and_finnish_tails(self):
        markup = 'Helsinki on Suomen pääkaupunki.\n|- class="vcard"\n| class="fn org" | X\n== Lähteet ==\nkirja'
        self.assertEqual(clean_wikitext(markup), "Helsinki on Suomen pääkaupunki.")


class BookTextTests(unittest.TestCase):
    def test_prose_joined_verse_kept(self):
        raw = ("*** START OF THE PROJECT GUTENBERG EBOOK X ***\n\n"
               "It is a truth universally acknowledged, that a single man in possession\n"
               "of a good fortune, must be in want of a _wife_.\n\n"
               "Mieleni minun tekevi,\naivoni ajattelevi\n\n"
               "*** END OF THE PROJECT GUTENBERG EBOOK X ***\nlicence text")
        self.assertEqual(book_text(raw), "It is a truth universally acknowledged, that a single man in possession "
                                         "of a good fortune, must be in want of a wife.\n\n"
                                         "Mieleni minun tekevi,\naivoni ajattelevi")

    def test_repairs_mis_decoded_greek(self):
        greek = "Η κυρία Κατίγκω δεν είπε περισσότερα και ο κύριος Γιάγκος " * 5
        broken = greek.encode("cp1253").decode("latin-1")
        self.assertEqual(repair_mojibake(broken, "el"), greek)
        self.assertEqual(repair_mojibake(greek, "el"), greek)                 # healthy text untouched
        self.assertEqual(repair_mojibake("Café crème " * 20, "fr"), "Café crème " * 20)

    def test_openings_spread_through_text(self):
        text = "\n\n".join(f"Paragraph number {i} is long enough to count as prose here." for i in range(100))
        picks = openings(text, 10, 125)
        self.assertEqual(len(picks), 10)
        self.assertTrue(picks[0].startswith("Paragraph number 0 "))
        self.assertTrue(picks[-1].startswith("Paragraph number 90 "))


class DocumentTests(unittest.TestCase):
    def test_writer_index_and_streaming_reader(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "docs.unit"
            docs = [("Sota", "Sota vei kaiken."), ("", "Ilman otsikkoa."), ("Rauha", "Rauha palasi 🌈.")]
            with DocumentWriter(path, {"source": "test"}) as w:
                for title, body in docs:
                    w.add(title, body)
            unit = Unit.load(path)
            index = [json.loads(line) for line in open(path.with_suffix(".index.jsonl"))]
            self.assertEqual(len(index), 3)
            for entry, (title, body) in zip(index, docs):
                self.assertEqual(unit.index_of(tuple(entry["path"])), entry["cell"])  # paths address words
                self.assertEqual(unit.cells[entry["cell"]], title or body.split()[0])
                self.assertEqual("".join(unit.cells[entry["cell"]:entry["cell"] + entry["cells"]]),
                                 f"{title}\n\n{body}" if title else body)
            streamed = [t for _, t in iter_articles(path)]
            self.assertEqual(streamed, ["Sota\n\nSota vei kaiken.", "Ilman otsikkoa.", "Rauha\n\nRauha palasi 🌈."])
            self.assertEqual([t for _, t in iter_articles(path, {2})], ["Rauha\n\nRauha palasi 🌈."])

    def test_digest_documents_shards(self):
        with tempfile.TemporaryDirectory() as d:
            docs = ((f"T{i}", "x" * 50) for i in range(20))
            headers = digest_documents("demo", docs, Path(d), shard_chars=200)
            self.assertGreater(len(headers), 1)
            self.assertTrue(all(h["chars"] <= 200 + 60 for h in headers))
            self.assertTrue(all(h["length"] < h["chars"] for h in headers))  # words, fewer than chars
            total = sum(1 for p in Path(d).glob("demo-*.index.jsonl") for _ in open(p))
            self.assertEqual(total, 20)

    def test_tinystories_skips_leading_fragment(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "t.txt"
            path.write_text("u don't have to.\n<|endoftext|>\nOnce upon a time.\n<|endoftext|>\nThe end.\n")
            self.assertEqual([t for _, t in iter_tinystories(path)], ["Once upon a time.", "The end."])


if __name__ == "__main__":
    unittest.main()


class UpgradeTests(unittest.TestCase):
    def test_format1_text_upgrades_like_a_fresh_digest(self):
        import hashlib
        import random

        from unikoodi.corpus import upgrade
        from unikoodi.corpus.writers import DocumentWriter
        from unikoodi.unit import HEADER_SIZE, _encode_header

        rng = random.Random(1)
        words = ["hello", "maailma", " ", "  ", "\n", "\n\n", ",", "!", "ääkkö", "x_y", "🌈", "42"]
        docs = [(rng.choice(["", f"T{i}", " lead"]), "".join(rng.choice(words) for _ in range(rng.randint(0, 80))))
                for i in range(60)]
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            with DocumentWriter(d / "new.unit", {"s": 1}) as w:
                for title, body in docs:
                    w.add(title, body)
            body = (d / "new.unit").read_bytes()[HEADER_SIZE:]
            text = body.decode("utf-8")
            old = {"length": len(text), "depth": Unit.depth_for(len(text)), "pad": " ",
                   "sha256": hashlib.sha256(body).hexdigest(), "extra": {"s": 1}}
            (d / "old.unit").write_bytes(_encode_header(old) + body)
            entries = [json.loads(line) for line in open(d / "new.index.jsonl", encoding="utf-8")]
            with open(d / "old.index.jsonl", "w", encoding="utf-8") as f:
                for e in entries:
                    f.write(json.dumps({"title": e["title"], "start": e["start"], "length": e["length"]}) + "\n")
            with mock.patch.object(upgrade, "CHUNK", 7):  # words and documents split across reads
                header = upgrade.upgrade_unit(d / "old.unit")
            self.assertEqual(header, Unit.peek(d / "new.unit"))
            self.assertEqual([json.loads(line) for line in open(d / "old.index.jsonl", encoding="utf-8")], entries)
            self.assertEqual(Unit.load(d / "old.unit"), Unit.load(d / "new.unit"))
            self.assertIsNone(upgrade.upgrade_unit(d / "old.unit"))  # already format 2

    def test_typed_cells_get_a_cells_body(self):
        from unikoodi.cells import encode_v1
        from unikoodi.corpus import upgrade
        from unikoodi.unit import _encode_header

        values = ["K", ".", True, 3, None, None]
        text = "".join(map(encode_v1, values))
        body = text.encode("utf-8")
        import hashlib
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "typed.unit"
            header = {"length": len(text), "depth": 2, "sha256": hashlib.sha256(body).hexdigest(), "extra": {}}
            path.write_bytes(_encode_header(header) + body)
            header = upgrade.upgrade_unit(path)
            self.assertEqual(header["body"], "cells")
            self.assertEqual(Unit.load(path).cells, ("K", ".", True, 3))

    def test_text_with_a_few_private_use_characters_stays_text(self):
        import hashlib

        from unikoodi.corpus import upgrade
        from unikoodi.unit import _encode_header

        text = "An icon  in a long web page. " * 3 + "plain words " * 200
        body = text.encode("utf-8")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "web.unit"
            header = {"length": len(text), "depth": 5, "sha256": hashlib.sha256(body).hexdigest(), "extra": {}}
            path.write_bytes(_encode_header(header) + body)
            self.assertEqual(upgrade.upgrade_unit(path)["body"], "text")
            self.assertEqual(Unit.load(path).text, text)
