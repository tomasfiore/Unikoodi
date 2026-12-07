import pickle
import random
import tempfile
import unittest
from pathlib import Path

from unikoodi.cells import Colour
from unikoodi.unit import BRANCH, Unit, UnitWriter

SAMPLES = ["", "a", "abcde", "hello world, this is unit", "x " * 70, "Kalevala: Mieleni minun tekevi",
           "a    b", "ääkköset ja 🌈 emoji", "trailing  ", "\n\nTitle\n\n\nbody."]
MIXED = [3, True, 0.5, "word", None, Colour(255, 136, 0), 10 ** 30, -7, False, 0.0, "x"]


class WordTests(unittest.TestCase):
    def test_text_becomes_words_and_back(self):
        self.assertEqual(Unit("Hello, world!").cells, ("Hello", ",", " ", "world", "!"))
        for text in SAMPLES:
            u = Unit(text)
            self.assertEqual(u.text, text)
            self.assertEqual("".join(u.cells), text)
            self.assertTrue(u.is_text())

    def test_from_chars_is_one_cell_per_character(self):
        u = Unit.from_chars("ab  c")
        self.assertEqual(u.cells, ("a", "b", " ", " ", "c"))
        self.assertEqual((len(u), u.text, u.to_chars()), (5, "ab  c", "ab  c"))
        self.assertFalse(u.is_text())

    def test_values_are_checked(self):
        for bad in [1.5, -0.1, float("nan"), ""]:
            with self.assertRaises(ValueError):
                Unit.from_values([bad])
        for bad in [[1], 2 + 3j, object()]:
            with self.assertRaises(TypeError):
                Unit.from_values([bad])
        with self.assertRaises(ValueError):
            Unit.from_values([Colour(256, 0, 0)])


class StructureTests(unittest.TestCase):
    def test_depth_and_capacity(self):
        for cells, depth in [(0, 1), (5, 1), (6, 2), (25, 2), (26, 3)]:
            u = Unit.from_values([1] * cells)
            self.assertEqual(u.depth(), depth)
            self.assertEqual(u.capacity(), BRANCH ** depth)
            self.assertEqual(u.free_space(), BRANCH ** depth - cells)
        self.assertEqual(Unit("one two three").depth(), 1)   # five words

    def test_trailing_empty_cells_are_padding(self):
        u = Unit.from_values([1, None, 2, None, None])
        self.assertEqual(u.cells, (1, None, 2))
        self.assertEqual(u.values()[:5], [1, None, 2, None, None])

    def test_nested_round_trip(self):
        for u in [Unit(t) for t in SAMPLES] + [Unit.from_values(MIXED)]:
            nested = u.to_nested()
            self.assertEqual(len(nested), BRANCH)
            self.assertEqual(Unit.from_nested(nested), u)

    def test_nested_rejects_bad_shapes(self):
        with self.assertRaises(ValueError):
            Unit.from_nested(["a", "b"])
        with self.assertRaises(ValueError):
            Unit.from_nested([["a"] * 5, "b", "c", "d", "e"])

    def test_paths(self):
        u = Unit.from_values([0] * 100)
        for i in range(u.capacity()):
            self.assertEqual(u.index_of(u.path_of(i)), i)
        self.assertEqual(Unit.path_at(7, 2), (1, 2))
        self.assertEqual(Unit.index_at((1, 2)), 7)
        with self.assertRaises(IndexError):
            u.path_of(u.capacity())
        with self.assertRaises(ValueError):
            u.index_of((0,))

    def test_get_and_span(self):
        u = Unit("hello world, this is unit")       # 10 words: depth 2
        self.assertEqual(u.get((0, 3)), ",")
        self.assertEqual(u.get((0,)), ["hello", " ", "world", ",", " "])
        self.assertEqual(u.get((1,)), ["this", " ", "is", " ", "unit"])
        self.assertEqual(u.get((2, 0)), None)        # padding
        self.assertEqual(u.get(()), u.to_nested())
        self.assertEqual(u.span((1,)), (5, 5))
        self.assertEqual((u[2], u[-1], u[99]), ("world", "unit", None))
        with self.assertRaises(IndexError):
            u.get((0, 0, 0))

    def test_pretty_lists_every_leaf(self):
        self.assertEqual(len(Unit.from_values([0] * 30).pretty().splitlines()), 25)


class ValueTests(unittest.TestCase):
    def test_reading_values(self):
        u = Unit.from_values(MIXED)
        self.assertEqual(len(u), len(MIXED))
        self.assertEqual(u.depth(), 2)
        self.assertEqual(u.values(padded=False), MIXED)
        self.assertEqual(u.values()[len(MIXED):], [None] * (25 - len(MIXED)))
        self.assertEqual(u.value((1, 1)), 10 ** 30)
        self.assertEqual(u.text, "wordx")                 # only words make text
        self.assertEqual(u.kinds(), {"int": 3, "bool": 2, "unorm": 2, "word": 2, "empty": 1, "colour": 1})

    def test_kinds_stay_apart(self):
        self.assertNotEqual(Unit.from_values([1]), Unit.from_values([True]))
        self.assertNotEqual(Unit.from_values([1]), Unit.from_values([1.0]))
        self.assertEqual(len({Unit.from_values([1]), Unit.from_values([True]), Unit.from_values([1.0])}), 3)
        self.assertEqual(Unit.from_values([0]).distance(Unit.from_values([False])), 1)

    def test_colours(self):
        c = Colour.parse("#FF8800")
        self.assertEqual((c, c.hex, str(Colour(1, 2, 3, 4))), (Colour(255, 136, 0), "#ff8800", "#01020304"))
        self.assertEqual(Colour.parse("f80"), c)
        with self.assertRaises(ValueError):
            Colour.parse("#12345")

    def test_with_value(self):
        u = Unit.from_values([0] * 25).with_value((2, 3), True)
        self.assertEqual(u.value((2, 3)), True)
        self.assertEqual(u.to_nested()[2][3], True)
        self.assertEqual(Unit("a").with_value_at(7, 5).cells, ("a",) + (None,) * 6 + (5,))
        hello = Unit("hello world")
        self.assertEqual(hello.replace(hello.path_of(0), "Jello").text, "Jello world")

    def test_with_values_at(self):
        u = Unit.from_values([0] * 25)
        many = u.with_values_at({0: 3, 7: True, 24: "x"})
        one_by_one = u.with_value_at(0, 3).with_value_at(7, True).with_value_at(24, "x")
        self.assertEqual(many.cells, one_by_one.cells)
        self.assertEqual(u.cells, (0,) * 25)                          # the original is unchanged
        self.assertIs(u.with_values_at({}), u)
        self.assertEqual(Unit("a").with_values_at({3: 1}).cells, ("a", None, None, 1))
        with self.assertRaises(TypeError):                           # not something a cell holds
            u.with_values_at({1: object()})

    def test_negative_indexes_are_refused(self):
        u = Unit.from_values([1, 2, 3])
        with self.assertRaises(IndexError):
            u.with_value_at(-1, 9)                                     # it used to copy every cell
        with self.assertRaises(IndexError):
            u.with_values_at({0: 5, -2: 9})
        self.assertEqual(u.cells, (1, 2, 3))

    def test_is_text_for_every_way_of_making_a_unit(self):
        self.assertTrue(Unit("hello world").is_text())
        self.assertTrue(Unit.from_values(["hello", " ", "world"]).is_text())
        self.assertFalse(Unit.from_values(["hel", "lo"]).is_text())   # not how the text splits
        self.assertFalse(Unit.from_values(["a", 1]).is_text())
        self.assertFalse(Unit.from_chars("ab").is_text())
        self.assertTrue(Unit.from_chars("a ").is_text())
        big = Unit("word " * 100000)
        self.assertTrue(big.is_text())
        self.assertTrue(repr(big).startswith("Unit.from_values(["))        # quick: no re-tokenising

    def test_equal_units_hash_alike_and_kinds_stay_apart(self):
        a, b = Unit.from_values([1, "x", None, 0.5]), Unit.from_values([1, "x", None, 0.5])
        self.assertEqual(a, b)
        self.assertEqual(hash(a), hash(b))
        self.assertEqual(len({a, b}), 1)
        self.assertNotEqual(Unit.from_values([1]), Unit.from_values([True]))
        self.assertNotEqual(Unit.from_values([1]), Unit.from_values([1.0]))
        self.assertEqual(len({Unit.from_values([1]), Unit.from_values([True]), Unit.from_values([1.0])}), 3)
        self.assertEqual(Unit.from_chars("ab"), Unit.from_values(["a", "b"]))
        self.assertEqual(hash(Unit.from_chars("ab")), hash(Unit.from_values(["a", "b"])))

    def test_find_repeats_overlaps_and_kinds(self):
        u = Unit.from_values(["a", "a", "a", 1, True, 1, "a"])
        self.assertEqual([u.index_of(p) for p in u.find(["a", "a"])], [0, 1])
        self.assertEqual([u.index_of(p) for p in u.find([1])], [3, 5])        # not the True
        self.assertEqual([u.index_of(p) for p in u.find([True, 1])], [4])
        self.assertEqual(u.find(["b"]), [])
        self.assertEqual(u.find([]), [])
        self.assertEqual([u.index_of(p) for p in Unit("to be or not to be").find("to be")], [0, 8])

    def test_character_units_answer_without_making_their_cells(self):
        u = Unit.from_chars("abcdefghij" * 1000)
        self.assertEqual((u.value_at(3), u[3], u[-1], u[10 ** 4], u[2:5]), ("d", "d", "j", None, ("c", "d", "e")))
        self.assertEqual(u.cells_at(9998, 4), ("i", "j", None, None))
        self.assertEqual(u.subunit((0,)), Unit.from_chars(u.text[:5 ** (u.depth() - 1)]))
        self.assertEqual(list(u)[:3], ["a", "b", "c"])
        self.assertIsNone(u._cells)                                   # still just the string
        self.assertEqual(u.value_at(3), Unit.from_values(list(u.text)).value_at(3))

    def test_numpy_values(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("needs numpy")
        u = Unit.from_values([np.int64(4), np.bool_(True), np.float32(0.5)])
        self.assertEqual([type(v) for v in u], [int, bool, float])


class ImmutabilityTests(unittest.TestCase):
    def test_cannot_assign(self):
        u = Unit("abc")
        with self.assertRaises(AttributeError):
            u.text = "changed"
        with self.assertRaises(AttributeError):
            u.anything = 1

    def test_hash_and_eq(self):
        self.assertEqual({Unit("a b"): 1}[Unit("a b")], 1)
        self.assertEqual(Unit("ab"), Unit.from_values(["ab"]))
        self.assertNotEqual(Unit("ab"), Unit.from_chars("ab"))
        self.assertEqual(Unit.from_chars("ab"), Unit.from_values(["a", "b"]))

    def test_pickle(self):
        for u in [Unit("abc def"), Unit.from_values(MIXED), Unit.from_chars("x y")]:
            self.assertEqual(pickle.loads(pickle.dumps(u)), u)

    def test_type_checks(self):
        with self.assertRaises(TypeError):
            Unit(5)
        with self.assertRaises(TypeError):
            Unit.from_chars(["a"])


class SubtreeTests(unittest.TestCase):
    def test_split_merge_round_trip(self):
        for u in [Unit(t) for t in SAMPLES] + [Unit.from_values(MIXED)]:
            self.assertEqual(Unit.merge(u.split(), depth=u.depth()), u)

    def test_with_subunit(self):
        u = Unit("hello world, this is unit")
        self.assertEqual(u.with_subunit((1,), Unit("XYZ")).text, "hello world, XYZ")
        self.assertEqual(u.with_subunit((1,), Unit("XYZ")).cells[5:], ("XYZ",))
        self.assertEqual(u.subunit((0,)), Unit("hello world, "))
        with self.assertRaises(ValueError):
            u.with_subunit((1,), Unit("one two three four"))
        self.assertEqual(Unit("abc").with_subunit((4,), Unit("Z")).cells, ("abc", None, None, None, "Z"))

    def test_cells_at_pads_without_padding_everything(self):
        u = Unit.from_chars("abcdefg")
        self.assertEqual(u.cells_at(5, 5), ("f", "g", None, None, None))
        self.assertEqual(u.cells_at(20, 5), (None,) * 5)


class TransformTests(unittest.TestCase):
    def test_map_and_zip(self):
        u = Unit("abc def")
        self.assertEqual(u.map(str.upper), Unit("ABC DEF"))
        self.assertEqual(u.zip_with(Unit("abc xyz"), lambda a, b: a == b).values(padded=False),
                         [True, True, False, True, True])
        self.assertEqual(Unit.from_values([1, 2]).map(lambda v: v * 10).cells, (10, 20))
        with self.assertRaises(ValueError):
            u.map(lambda c: "")

    def test_reduce_counts_words(self):
        for text in SAMPLES:
            u = Unit(text)
            count = u.reduce(lambda cs: sum(c is not None and not c.isspace() for c in cs), sum)
            self.assertEqual(count, sum(not c.isspace() for c in u.cells))

    def test_reduce_shape(self):
        Unit.from_values([0] * 130).reduce(lambda cs: 1, lambda vs: self.assertEqual(len(vs), BRANCH) or 1)


class ComparisonTests(unittest.TestCase):
    def test_diff_patch_random(self):
        rng = random.Random(0)
        pool = ["a", "b", 1, True, 0.5, None, Colour(1, 2, 3)]
        for _ in range(200):
            a = Unit.from_values(rng.choice(pool) for _ in range(rng.randint(0, 40)))
            b = Unit.from_values(rng.choice(pool) for _ in range(rng.randint(0, 40)))
            self.assertEqual(a.patch(a.diff(b)), b)
            self.assertEqual(a.distance(b), len(a.diff(b)))

    def test_level_similarity(self):
        a, b = Unit("hello world, this is unit!"), Unit("hello world, this is unix!")
        sim = a.level_similarity(b)
        self.assertEqual(sim[0], 0.0)
        self.assertEqual(len(sim), a.depth() + 1)
        self.assertEqual(Unit("abc").level_similarity(Unit("abc")), [1.0, 1.0])

    def test_find(self):
        self.assertEqual(Unit("this is it").find("is"), [(2,)])
        self.assertEqual(Unit("this is it").find(" it"), [(3,)])
        self.assertEqual(Unit.from_values([1, True, 1]).find([1]), [(0,), (2,)])
        self.assertEqual(Unit("abc").find(""), [])


class SerialisationTests(unittest.TestCase):
    def test_json_and_bytes(self):
        for u in [Unit(t) for t in SAMPLES] + [Unit.from_values(MIXED), Unit.from_chars("a  b")]:
            self.assertEqual(Unit.from_json(u.to_json()), u)
            self.assertEqual(Unit.from_bytes(u.to_bytes()), u)
        self.assertIn('"text"', Unit("plain words").to_json())
        self.assertIn('{"colour": "#ff8800"}', Unit.from_values([Colour(255, 136, 0)]).to_json())

    def test_runs_pack_small(self):
        self.assertLess(len(Unit.from_values([None] * 10000 + [1]).to_bytes()), 10)
        self.assertLess(len(Unit.from_values([Colour(9, 9, 9)] * 10000).to_bytes()), 10)

    def test_unit_file_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x.unit"
            for u in [Unit(t) for t in SAMPLES] + [Unit.from_values(MIXED), Unit.from_chars("a  b")]:
                header = u.save(path)
                self.assertEqual(Unit.load(path), u)
                self.assertEqual(Unit.peek(path), header)
                self.assertEqual((header["format"], header["length"], header["depth"]), (2, len(u), u.depth()))
                self.assertEqual(header["body"], "text" if u.is_text() else "cells")

    def test_text_body_is_plain_text(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "t.unit"
            Unit("Sota ja rauha 🌈").save(path)
            self.assertEqual(path.read_bytes()[4096:].decode("utf-8"), "Sota ja rauha 🌈")
            self.assertEqual(Unit.peek(path)["chars"], 15)

    def test_unit_writer_streams_and_reports_offsets(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "s.unit"
            with UnitWriter(path, extra={"source": "test"}) as w:
                offsets = [(w.write(p), w.last_cell) for p in ["Sota", " ja ", "rauha 🌈", "x", "y z"]]
            # "x" and "y z" join the word before them: "🌈" is a symbol, "xy" one word
            self.assertEqual(offsets, [(0, 0), (4, 1), (8, 4), (15, 7), (16, 7)])
            u = Unit.load(path)
            self.assertEqual(u.text, "Sota ja rauha 🌈xy z")
            self.assertEqual(u.cells, tuple(Unit("Sota ja rauha 🌈xy z").cells))
            self.assertEqual(Unit.peek(path)["extra"], {"source": "test"})
            with self.assertRaises(RuntimeError):
                with UnitWriter(Path(d) / "bad.unit") as w:
                    w.write("x")
                    raise RuntimeError
            self.assertFalse((Path(d) / "bad.unit").exists())
            self.assertFalse((Path(d) / "bad.unit.tmp").exists())

    def test_cell_writer(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "c.unit"
            with UnitWriter(path, cells=True) as w:
                self.assertEqual(w.write([1, 2, None]), 0)
                self.assertEqual(w.write(["a", None, None]), 3)
            self.assertEqual(Unit.load(path).cells, (1, 2, None, "a"))
            self.assertEqual(Unit.peek(path)["length"], 4)

    def test_format_1_files_still_load(self):
        import hashlib
        import json
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "old.unit"
            text = "ab" + chr(0xE003) + chr(0xE011) + chr(0xE0FF) + chr(0xE1FF) + "c"
            data = text.encode("utf-8")
            header = {"length": len(text), "depth": 2, "pad": " ", "sha256": hashlib.sha256(data).hexdigest(),
                      "extra": {}}
            line = b"UNIT/1 " + json.dumps(header).encode()
            path.write_bytes(line.ljust(4095, b" ") + b"\n" + data)
            u = Unit.load(path)
            self.assertEqual(u.cells, ("a", "b", 3, True, None, 1.0, "c"))
            self.assertEqual(u.to_chars(), text)
            Unit.annotate(path, title="old")                    # still a format 1 file
            self.assertTrue(path.read_bytes().startswith(b"UNIT/1 "))

    def test_annotate_rewrites_header_only(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "a.unit"
            with UnitWriter(path, extra={"title": "Kalevala"}) as w:
                w.write("Mieleni minun tekevi")
            before = path.read_bytes()
            header = Unit.annotate(path, colour="#E01E1E80", title=None)
            self.assertEqual(header["extra"], {"colour": "#E01E1E80"})
            self.assertEqual(Unit.peek(path)["extra"]["colour"], "#E01E1E80")
            self.assertEqual(path.read_bytes()[4096:], before[4096:])   # cells untouched
            self.assertEqual(Unit.load(path).text, "Mieleni minun tekevi")  # checksum still valid
            with self.assertRaises(ValueError):
                Unit.annotate(path, huge="x" * 5000)
            self.assertEqual(Unit.peek(path)["extra"], {"colour": "#E01E1E80"})  # unchanged after refusal

    def test_corrupt_unit_file_is_detected(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "c.unit"
            Unit("hello world").save(path)
            data = bytearray(path.read_bytes())
            data[-1] = ord("D")
            path.write_bytes(bytes(data))
            with self.assertRaises(ValueError):
                Unit.load(path)

    def test_digest_is_stable(self):
        self.assertEqual(Unit("abc").digest(), Unit("abc").digest())
        self.assertNotEqual(Unit("abc").digest(), Unit("abd").digest())
        self.assertNotEqual(Unit.from_values([1]).digest(), Unit.from_values([True]).digest())


if __name__ == "__main__":
    unittest.main()
