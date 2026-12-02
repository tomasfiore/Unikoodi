import tempfile
import unittest
from pathlib import Path

from unikoodi import Unit, cells


class EncodingTests(unittest.TestCase):
    def test_round_trip_each_kind(self):
        for v in [0, 1, 2, 3, 4, 5, True, False, None, "a", "ä", "🌈", " "]:
            self.assertEqual(cells.decode(cells.encode(v)), v, repr(v))
            self.assertIs(type(cells.decode(cells.encode(v))), type(v))
        for v in [0.0, 0.25, 0.5, 1.0, 1 / 3]:
            back = cells.decode(cells.encode(v))
            self.assertIsInstance(back, float)
            self.assertAlmostEqual(back, v, delta=0.5 / 255)
        self.assertEqual(cells.decode(cells.encode(1.0)), 1.0)
        self.assertEqual(cells.decode(cells.encode(0.0)), 0.0)

    def test_bool_and_int_stay_distinct(self):
        self.assertNotEqual(cells.encode(True), cells.encode(1))
        self.assertNotEqual(cells.encode(False), cells.encode(0))
        self.assertNotEqual(cells.encode(0), cells.encode(0.0))

    def test_rejects_out_of_range(self):
        for bad in [6, -1, 1.5, -0.1]:
            with self.assertRaises(ValueError):
                cells.encode(bad)
        for bad in ["ab", 2 + 3j, [1]]:
            with self.assertRaises(TypeError):
                cells.encode(bad)

    def test_kinds_and_text_untouched(self):
        self.assertEqual([cells.kind(cells.encode(v)) for v in [3, True, 0.5, None, "x"]],
                         ["int", "bool", "unorm", "empty", "char"])
        self.assertFalse(any(cells.is_typed(c) for c in "Hello, maailma! 🌈 日本"))


class UnitValueTests(unittest.TestCase):
    def test_from_values_and_reading(self):
        u = Unit.from_values([3, True, 0.5, "a", None, 0, False, 1.0])
        self.assertEqual(len(u), 8)
        self.assertEqual(u.depth(), 2)
        vals = u.values()
        self.assertEqual(len(vals), 25)
        self.assertEqual(vals[:2], [3, True])
        self.assertAlmostEqual(vals[2], 0.5, delta=0.5 / 255)
        self.assertEqual(vals[3:8], ["a", None, 0, False, 1.0])
        self.assertEqual(vals[8:], [None] * 17)               # padding reads as empty
        self.assertEqual(u.value((0, 0)), 3)
        self.assertEqual(u.value_at(20), None)
        self.assertEqual(u.kinds(), {"int": 2, "bool": 2, "unorm": 2, "char": 1, "empty": 1})

    def test_with_value_and_nested(self):
        u = Unit.from_values([0] * 25).with_value((2, 3), True)
        self.assertEqual(u.value((2, 3)), True)
        nested = u.nested_values()
        self.assertEqual(nested[2][3], True)
        self.assertEqual(nested[0], [0, 0, 0, 0, 0])

    def test_map_values_and_mixing_with_text(self):
        u = Unit.from_values(list("ab") + [1, 2, 3])
        doubled = u.map_values(lambda v: min(5, v * 2) if isinstance(v, int) else v.upper())
        self.assertEqual(doubled.values(padded=False), ["A", "B", 2, 4, 5])

    def test_structure_operations_still_work(self):
        a = Unit.from_values([1, 2, 3, True, 0.25])
        b = a.with_value((0, 4), 0.75) if a.depth() == 2 else a.with_value((4,), 0.75)
        self.assertEqual(a.patch(a.diff(b)), b)
        self.assertEqual(Unit.merge(a.split(), depth=a.depth()), a)
        with tempfile.TemporaryDirectory() as d:
            a.save(Path(d) / "v.unit")
            self.assertEqual(Unit.load(Path(d) / "v.unit").values(), a.values())


if __name__ == "__main__":
    unittest.main()
