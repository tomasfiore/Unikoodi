import io
import unittest

try:
    from PIL import Image
except ImportError:  # the [image] extra is not installed
    raise unittest.SkipTest("needs the [image] extra") from None

from unikoodi.image import pixel_order, text_to_image
from unikoodi.unit import Unit


def gradient(w=125, h=125):
    img = Image.new("RGB", (w, h))
    px = img.load()
    for y in range(h):
        for x in range(w):
            px[x, y] = (x * 255 // (w - 1), y * 255 // (h - 1), 128)
    return img


def mean_error(a, b) -> float:
    pa, pb = a.convert("RGB").load(), b.convert("RGB").load()
    total = sum(abs(pa[x, y][c] - pb[x, y][c]) for y in range(a.height) for x in range(a.width) for c in range(3))
    return total / (a.width * a.height * 3)


class LayoutTests(unittest.TestCase):
    def test_paths_interleave_rows_and_columns(self):
        order = pixel_order(25)
        self.assertEqual(len(set(order)), 625)                  # every pixel exactly once
        u = Unit("x" * 625)
        for i, (y, x) in enumerate(order):
            p = u.path_of(i)
            self.assertEqual((p[0] * 5 + p[2], p[1] * 5 + p[3]), (y, x))

    def test_depth2_branch_is_a_5x5_tile(self):
        order = pixel_order(125)
        tile = order[25 * 7:25 * 8]                            # the 8th depth-2 node
        ys, xs = {y for y, _ in tile}, {x for _, x in tile}
        self.assertEqual((len(ys), len(xs)), (5, 5))
        self.assertEqual((max(ys) - min(ys), max(xs) - min(xs)), (4, 4))

    def test_rejects_other_sides(self):
        with self.assertRaises(ValueError):
            pixel_order(100)


class RoundTripTests(unittest.TestCase):
    def test_modes(self):
        img = gradient()
        for mode, limit in [("rgb64", 45), ("rgb4096", 6), ("gray256", None)]:
            u = Unit.from_image(img, side=125, mode=mode)
            self.assertEqual(u.depth(), 6)
            self.assertEqual(len(u), 125 * 125)
            back = u.to_image()
            self.assertEqual(back.size, (125, 125))
            if limit:
                self.assertLess(mean_error(img, back), limit, mode)
            else:
                grey = img.convert("L").convert("RGB")
                self.assertLess(mean_error(grey, back), 2)

    def test_alphabets(self):
        img = gradient(25, 25)
        self.assertTrue(Unit.from_image(img, 25).text.isascii())
        self.assertTrue(all(0x4E00 <= ord(c) < 0x5E00 for c in Unit.from_image(img, 25, "rgb4096").text))
        self.assertTrue(all(0x2800 <= ord(c) < 0x2900 for c in Unit.from_image(img, 25, "gray256").text))
        self.assertNotIn(" ", Unit.from_image(img, 25).text)

    def test_file_formats(self):
        img = gradient(60, 40)
        for fmt in ("PNG", "JPEG", "GIF", "BMP", "WEBP", "TIFF"):
            buf = io.BytesIO()
            img.save(buf, fmt)
            buf.seek(0)
            u = Unit.from_image(buf, side=25)
            self.assertEqual(len(u), 625, fmt)

    def test_letterbox_keeps_aspect(self):
        wide = Image.new("RGB", (200, 40), (255, 255, 255))
        back = Unit.from_image(wide, side=25, mode="gray256").to_image()
        self.assertEqual(back.getpixel((12, 0)), (0, 0, 0))      # black bars top and bottom
        self.assertEqual(back.getpixel((12, 12)), (255, 255, 255))

    def test_transparency_uses_background(self):
        clear = Image.new("RGBA", (25, 25), (255, 0, 0, 0))
        u = Unit.from_image(clear, side=25, mode="rgb4096", background=(0, 0, 255))
        self.assertEqual(u.to_image().getpixel((3, 3)), (0, 0, 255))

    def test_saved_unit_redraws(self):
        import tempfile
        from pathlib import Path
        u = Unit.from_image(gradient(), side=125)
        with tempfile.TemporaryDirectory() as d:
            u.save(Path(d) / "p.unit")
            self.assertEqual(Unit.load(Path(d) / "p.unit").to_image().tobytes(), u.to_image().tobytes())

    def test_mixed_alphabets_rejected(self):
        with self.assertRaises(ValueError):
            text_to_image("A" + chr(0x2800) * 24)


if __name__ == "__main__":
    unittest.main()
