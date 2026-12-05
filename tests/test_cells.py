import unittest

from unikoodi import cells
from unikoodi.cells import Colour


class TokenizeTests(unittest.TestCase):
    def test_words_whitespace_and_marks(self):
        self.assertEqual(cells.tokenize("Hi, you  two!\n\n"), ["Hi", ",", " ", "you", "  ", "two", "!", "\n\n"])
        self.assertEqual(cells.tokenize("ääkköset 2024 🌈"), ["ääkköset", " ", "2024", " ", "🌈"])
        for text in ["", "don't", "a—b", "x​y", "日本語の文", "  lead and trail  "]:
            self.assertEqual("".join(cells.tokenize(text)), text)


class KindTests(unittest.TestCase):
    def test_kinds(self):
        values = ["x", 3, True, Colour(1, 2, 3), 0.5, None]
        self.assertEqual([cells.kind(v) for v in values], list(cells.KINDS))

    def test_check_normalises_and_rejects(self):
        self.assertIs(cells.check(True), True)
        self.assertEqual(cells.check(10 ** 40), 10 ** 40)
        self.assertEqual(cells.check(1), 1)
        for bad in [1.5, -0.1, float("nan"), ""]:
            with self.assertRaises(ValueError):
                cells.check(bad)
        for bad in [[1], 2 + 3j, b"x"]:
            with self.assertRaises(TypeError):
                cells.check(bad)

    def test_same_keeps_kinds_apart(self):
        self.assertTrue(cells.same(1, 1))
        self.assertFalse(cells.same(1, True))
        self.assertFalse(cells.same(1, 1.0))
        self.assertFalse(cells.same(Colour(1, 2, 3), (1, 2, 3, 255)))

    def test_colour_helper(self):
        self.assertEqual(cells.colour("#102030"), Colour(16, 32, 48))
        self.assertEqual(cells.colour((1, 2, 3, 4)), Colour(1, 2, 3, 4))
        with self.assertRaises(ValueError):
            cells.colour((300, 0, 0))


class PackTests(unittest.TestCase):
    def test_round_trip(self):
        values = ["word", " ", "🌈", 0, 5, -5, 10 ** 50, -(10 ** 50), True, False, 0.0, 1.0, 1 / 3,
                  Colour(255, 136, 0), Colour(1, 2, 3, 4), None, None, "x", "x", "x", 7]
        back = cells.unpack(cells.pack(values))
        self.assertEqual(back, values)
        self.assertEqual([type(v) for v in back], [type(v) for v in values])

    def test_iter_unpack_streams_the_same_cells(self):
        values = ["a", "a", "a", None, None, 3, Colour(1, 2, 3), 0.5, True, "b"]
        self.assertEqual(list(cells.iter_unpack(memoryview(cells.pack(values)))), values)

    def test_trailing_empties_are_dropped(self):
        self.assertEqual(cells.unpack(cells.pack([1, None, None])), [1])

    def test_streaming_packer_matches(self):
        values = [1, 1, None, None, "a", "a", "a", Colour(0, 0, 0)]
        p = cells.Packer()
        streamed = p.feed(values[:3]) + p.feed(values[3:6]) + p.feed(values[6:]) + p.close()
        self.assertEqual(streamed, cells.pack(values))


class Version1Tests(unittest.TestCase):
    def test_v1_characters(self):
        for v in [0, 5, True, False, None, "a", 1.0, 0.0]:
            self.assertTrue(cells.same(cells.decode_v1(cells.encode_v1(v)), v), v)
        self.assertAlmostEqual(cells.decode_v1(cells.encode_v1(0.5)), 0.5, delta=0.5 / 255)
        for bad in [6, "ab", Colour(0, 0, 0)]:
            with self.assertRaises(ValueError):
                cells.encode_v1(bad)


if __name__ == "__main__":
    unittest.main()
