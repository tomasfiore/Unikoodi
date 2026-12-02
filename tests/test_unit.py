import pickle
import random
import tempfile
import unittest
from pathlib import Path

from unikoodi.unit import BRANCH, Unit, UnitWriter

SAMPLES = ["", "a", "abcde", "abcdef", "hello world, this is unit", "x" * 125, "y" * 126,
           "Kalevala: Mieleni minun tekevi", "a    b"]


class StructureTests(unittest.TestCase):
    def test_depth_and_capacity(self):
        for text, depth in [("", 1), ("abcde", 1), ("abcdef", 2), ("x" * 25, 2), ("x" * 26, 3)]:
            u = Unit(text)
            self.assertEqual(u.depth(), depth)
            self.assertEqual(u.capacity(), BRANCH ** depth)
            self.assertEqual(u.free_space(), BRANCH ** depth - len(text))

    def test_nested_round_trip(self):
        for text in SAMPLES:
            u = Unit(text)
            nested = u.to_nested()
            self.assertEqual(len(nested), BRANCH)
            self.assertEqual(Unit.from_nested(nested), Unit(text.rstrip()))

    def test_nested_rejects_bad_shapes(self):
        with self.assertRaises(ValueError):
            Unit.from_nested(["a", "b"])
        with self.assertRaises(ValueError):
            Unit.from_nested(["ab", "c", "d", "e", "f"])

    def test_paths(self):
        u = Unit("x" * 100)
        for i in range(u.capacity()):
            self.assertEqual(u.index_of(u.path_of(i)), i)
        self.assertEqual(Unit.path_at(7, 2), (1, 2))
        self.assertEqual(Unit.index_at((1, 2)), 7)
        with self.assertRaises(IndexError):
            u.path_of(u.capacity())
        with self.assertRaises(ValueError):
            u.index_of((0,))

    def test_get_and_span(self):
        u = Unit("hello world, this is unit")
        self.assertEqual(u.get((1, 2)), "o")
        self.assertEqual(u.get((0,)), list("hello"))
        self.assertEqual(u.get(()), u.to_nested())
        self.assertEqual(u.span((1,)), (5, 5))
        with self.assertRaises(IndexError):
            u.get((0, 0, 0))

    def test_pretty_lists_every_leaf(self):
        self.assertEqual(len(Unit("x" * 30).pretty().splitlines()), 25)


class ImmutabilityTests(unittest.TestCase):
    def test_cannot_assign(self):
        u = Unit("abc")
        with self.assertRaises(AttributeError):
            u.text = "changed"
        with self.assertRaises(AttributeError):
            u.anything = 1

    def test_hash_and_eq(self):
        self.assertEqual({Unit("a"): 1}[Unit("a")], 1)
        self.assertNotEqual(Unit("a"), Unit("a", pad="_"))

    def test_pickle(self):
        u = Unit("abc", pad="_")
        self.assertEqual(pickle.loads(pickle.dumps(u)), u)

    def test_type_checks(self):
        with self.assertRaises(TypeError):
            Unit(5)
        with self.assertRaises(ValueError):
            Unit("a", pad="")


class SubtreeTests(unittest.TestCase):
    def test_split_merge_round_trip(self):
        for text in SAMPLES:
            u = Unit(text.rstrip())
            self.assertEqual(Unit.merge(u.split(), depth=u.depth()), u, text)

    def test_with_subunit(self):
        u = Unit("hello world, this is unit")
        self.assertEqual(u.with_subunit((1,), Unit("XYZ")).text, "helloXYZ  d, this is unit")
        self.assertEqual(u.subunit((0,)), Unit("hello"))
        with self.assertRaises(ValueError):
            u.with_subunit((1,), Unit("toolong"))

    def test_replace(self):
        u = Unit("hello world")
        self.assertEqual(u.replace(u.path_of(0), "J").text, "Jello world")


class TransformTests(unittest.TestCase):
    def test_map_and_zip(self):
        u = Unit("abc")
        self.assertEqual(u.map(str.upper), Unit("ABC"))
        self.assertEqual(u.zip_with(Unit("abd"), lambda a, b: "=" if a == b else "!").text, "==!==")
        with self.assertRaises(ValueError):
            u.map(lambda c: "xx")

    def test_reduce_counts_characters(self):
        for text in SAMPLES:
            u = Unit(text)
            count = u.reduce(lambda cs: sum(c != " " for c in cs), sum)
            self.assertEqual(count, sum(c != " " for c in text))

    def test_reduce_shape(self):
        # node() always receives exactly five values
        Unit("x" * 130).reduce(lambda cs: 1, lambda vs: self.assertEqual(len(vs), BRANCH) or 1)


class ComparisonTests(unittest.TestCase):
    def test_diff_patch_random(self):
        rng = random.Random(0)
        for _ in range(200):
            a = Unit("".join(rng.choice("ab ") for _ in range(rng.randint(0, 40))).rstrip())
            b = Unit("".join(rng.choice("ab ") for _ in range(rng.randint(0, 40))).rstrip())
            self.assertEqual(a.patch(a.diff(b)), b)
            self.assertEqual(a.distance(b), len(a.diff(b)))

    def test_level_similarity(self):
        a, b = Unit("hello world, this is unit!"), Unit("hello world, this is unix!")
        sim = a.level_similarity(b)
        self.assertEqual(sim[0], 0.0)
        self.assertEqual(len(sim), a.depth() + 1)
        self.assertEqual(Unit("abc").level_similarity(Unit("abc")), [1.0, 1.0])

    def test_find(self):
        self.assertEqual(Unit("this is").find("is"), [(0, 2), (1, 0)])
        self.assertEqual(Unit("abc").find(""), [])


class SerialisationTests(unittest.TestCase):
    def test_codes_and_json(self):
        for text in SAMPLES:
            u = Unit(text.rstrip())
            self.assertEqual(Unit.from_codes(u.to_codes()), u)
        trailing = Unit("ab  ")
        self.assertEqual(Unit.from_json(trailing.to_json()), trailing)

    def test_unit_file_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            for text in SAMPLES + ["trailing  ", "ääkköset ja 🌈 emoji"]:
                path = Path(d) / "x.unit"
                header = Unit(text, pad="_").save(path)
                self.assertEqual(Unit.load(path), Unit(text, pad="_"))
                self.assertEqual(Unit.peek(path), header)
                self.assertEqual(header["depth"], Unit(text).depth())

    def test_unit_writer_streams_and_reports_offsets(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "s.unit"
            with UnitWriter(path, extra={"source": "test"}) as w:
                offsets = [w.write(p) for p in ["Sota", " ja ", "rauha 🌈"]]
            self.assertEqual(offsets, [0, 4, 8])
            self.assertEqual(Unit.load(path).text, "Sota ja rauha 🌈")
            self.assertEqual(Unit.peek(path)["extra"], {"source": "test"})
            with self.assertRaises(RuntimeError):
                with UnitWriter(Path(d) / "bad.unit") as w:
                    w.write("x")
                    raise RuntimeError
            self.assertFalse((Path(d) / "bad.unit").exists())
            self.assertFalse((Path(d) / "bad.unit.tmp").exists())

    def test_annotate_rewrites_header_only(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "a.unit"
            with UnitWriter(path, extra={"title": "Kalevala"}) as w:
                w.write("Mieleni minun tekevi")
            before = path.read_bytes()
            header = Unit.annotate(path, colour="#E01E1E80", title=None)
            self.assertEqual(header["extra"], {"colour": "#E01E1E80"})
            self.assertEqual(Unit.peek(path)["extra"]["colour"], "#E01E1E80")
            self.assertEqual(path.read_bytes()[4096:], before[4096:])   # text untouched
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

    def test_cells_slices_without_full_padding(self):
        u = Unit("abcdefg")
        self.assertEqual(u.cells(5, 5), "fg   ")
        self.assertEqual(u.cells(20, 5), "     ")
        self.assertEqual(u.with_subunit((4,), Unit("Z")).text, "abcdefg" + " " * 13 + "Z")

    def test_digest_is_stable(self):
        self.assertEqual(Unit("abc").digest(), Unit("abc").digest())
        self.assertNotEqual(Unit("abc").digest(), Unit("abd").digest())


if __name__ == "__main__":
    unittest.main()
