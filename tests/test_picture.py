import io
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    from PIL import Image
except ImportError:  # the [image] extra is not installed
    raise unittest.SkipTest("needs the [image] extra") from None

from unikoodi import picture
from unikoodi.cells import Colour
from unikoodi.unit import Unit


def exact(img) -> bool:
    back = Unit.from_picture(img).to_picture()
    return back.mode == img.mode and back.size == img.size and back.tobytes() == img.tobytes()


class LosslessTests(unittest.TestCase):
    def test_every_pixel_comes_back(self):
        rng = np.random.default_rng(0)
        for w, h in [(1, 1), (5, 5), (7, 3), (126, 4), (33, 80)]:
            for mode in ("RGB", "RGBA"):
                ch = len(mode)
                noise = rng.integers(0, 256, (h, w, ch), dtype=np.uint8)
                ramp = (np.add.outer(np.arange(h), np.arange(w))[..., None] * np.arange(1, ch + 1) % 256)
                flat = np.full((h, w, ch), 77, np.uint8)
                for a in (noise, ramp.astype(np.uint8), flat):
                    self.assertTrue(exact(Image.fromarray(a)), (w, h, mode))

    def test_other_modes_become_rgb_or_rgba(self):
        grey = Image.linear_gradient("L").resize((40, 30))
        back = Unit.from_picture(grey).to_picture()
        self.assertEqual(back.mode, "RGB")
        self.assertEqual(back.tobytes(), grey.convert("RGB").tobytes())
        clear = Image.new("RGBA", (12, 12), (255, 0, 0, 0))
        self.assertTrue(exact(clear))
        pal = Image.new("RGB", (20, 20), (10, 20, 30)).convert("P")
        self.assertEqual(Unit.from_picture(pal).to_picture().tobytes(), pal.convert("RGB").tobytes())

    def test_layout(self):
        img = Image.new("RGB", (60, 30), (9, 9, 9))
        img.paste((200, 0, 0), (0, 0, 5, 5))
        img.putpixel((7, 2), (1, 2, 3))
        u = Unit.from_picture(img)
        meta = picture.info(u)
        self.assertEqual((meta["width"], meta["height"], meta["mode"], meta["t"]), (60, 30, "RGB", 2))
        self.assertEqual(u.depth(), 5)                              # header branch + 25 x 25 tile grid
        tiles = u.subunit((1,))
        self.assertEqual(tiles.value_at(0), Colour(200, 0, 0))      # tile (0, 0): flat red
        self.assertIsInstance(tiles.value_at(1), int)               # tile (0, 1): holds the odd pixel
        self.assertEqual(tiles.value_at(2), Colour(9, 9, 9))        # tile (0, 2) = path (0, 2)
        self.assertIsNone(tiles.value((4, 4, 4, 4)))                # tile (24, 24): outside
        s = picture.stats(u)
        self.assertEqual(s["flat_tiles"] + s["coded_tiles"], 12 * 6)

    def test_flat_pictures_are_tiny(self):
        u = Unit.from_picture(Image.new("RGB", (500, 400), (30, 60, 90)))
        self.assertLess(len(u.to_bytes()), 400)

    def test_saved_picture_unit(self):
        img = Image.fromarray(np.random.default_rng(1).integers(0, 256, (20, 30, 3), dtype=np.uint8))
        with tempfile.TemporaryDirectory() as d:
            buf = io.BytesIO()
            img.save(buf, "PNG")
            Unit.from_picture(io.BytesIO(buf.getvalue())).save(Path(d) / "p.unit")
            self.assertEqual(Unit.load(Path(d) / "p.unit").to_picture().tobytes(), img.tobytes())

    def test_rejects_other_units(self):
        with self.assertRaises(ValueError):
            Unit("not a picture").to_picture()


if __name__ == "__main__":
    unittest.main()
