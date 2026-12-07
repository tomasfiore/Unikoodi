"""Unipixel screens: the Pixels frame, and every arcade game drawn straight onto the grid."""
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("numpy is not installed") from None

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
sys.path.insert(0, str(EXAMPLES))

import unit_breaker  # noqa: E402
import unit_chess  # noqa: E402
import unit_hopper  # noqa: E402
import unit_racer  # noqa: E402
import unit_rally  # noqa: E402
import unitgame  # noqa: E402
from unitpixel import COLOURS, FONT, OPACITIES, Pixels, Unipixels, codes_unit, unit_codes  # noqa: E402

_saved, _tmp = None, None


def setUpModule():  # records go to a scratch folder, never the user's home
    global _saved, _tmp
    _tmp = tempfile.TemporaryDirectory()
    _saved, unitgame.RECORDS_PATH = unitgame.RECORDS_PATH, Path(_tmp.name) / "arcade.unit"


def tearDownModule():
    unitgame.RECORDS_PATH = _saved
    _tmp.cleanup()


def frame() -> Pixels:
    cols, rows, _ = Unipixels().native(960, 700)
    return Pixels(cols, rows)


class PixelsTests(unittest.TestCase):
    def test_native_grid_is_about_200_across_and_at_least_3_pixels(self):
        self.assertEqual(Unipixels().native(960, 700), (240, 175, 4))
        self.assertEqual(Unipixels().native(400, 300)[2], 3)

    def test_shapes_text_and_codes(self):
        fr = Pixels(40, 20)
        fr.rect(2, 2, 6, 5, (255, 0, 0))
        self.assertTrue((fr.rgb[2:5, 2:6] == (255, 0, 0)).all())
        self.assertTrue((fr.alpha[2:5, 2:6] == 1).all())
        self.assertAlmostEqual(float(fr.alpha[0, 0]), 0.3, places=5)    # the background: see-through
        fr.text(10, 10, "Hi!", (255, 255, 255))                          # lower case shown as upper
        lit = sum(int(FONT[ch].sum()) for ch in "HI!")
        self.assertEqual(int(fr.crisp[10:15, 10:22].sum()), lit)           # text is never dithered
        self.assertEqual(Pixels.text_width("½"), Pixels.text_width("1/2"))  # symbols the font lacks
        codes = fr.codes()
        self.assertEqual(codes.shape, (20, 40))
        self.assertTrue(((codes >= 0) & (codes < COLOURS * OPACITIES)).all())
        self.assertTrue((unit_codes(codes_unit(codes)).reshape(20, 40) == codes).all())   # a frame is a Unit

    def test_a_sprite_layer_is_stamped_with_an_outline(self):
        fr = Pixels(20, 20, (0, 0, 255), 0.3)
        layer = fr.layer()
        layer.rect(5, 5, 10, 10, (255, 255, 255))
        fr.stamp(layer, (1, 2, 3))
        self.assertTrue((fr.rgb[5:10, 5:10] == 255).all())
        self.assertTrue((fr.rgb[4, 5:10] == (1, 2, 3)).all())             # the ring round it
        self.assertTrue((fr.rgb[0, 0] == (0, 0, 255)).all())              # the rest untouched
        self.assertTrue(fr.crisp[5:10, 5:10].all())

    def test_plane_clips_to_its_box(self):
        fr = Pixels(30, 30)
        fr.plane(10, 10, 2, clip=(10, 10, 20, 20)).rect(-10, -10, 100, 100, (0, 255, 0))
        drawn = fr.alpha == 1
        self.assertEqual(int(drawn.sum()), 100)
        self.assertTrue(drawn[10:20, 10:20].all())


class GameScreensTests(unittest.TestCase):
    """Each game draws every screen it has (menus, play, dialogs) without leaving the grid."""

    def check(self, module, game):
        fr = frame()
        module.pixels(fr, game)
        codes = fr.codes()
        self.assertEqual(codes.shape, (fr.rows, fr.cols))
        self.assertGreater(len(np.unique(codes)), 20)                  # a picture, not a blank

    def test_hopper(self):
        h = unit_hopper
        records = unitgame.RECORDS.new(hopper_best=50)
        for screen in (h.TITLE, h.PLAYING, h.PAUSED, h.OVER):
            for points in (0, 650, 900):                              # day, dusk, night
                s, o, _ = h.new_game(records, screen=screen)
                s = h.put(s, dist=points * unitgame.SCALE, duck=2 if points == 650 else 0, crash=5, show=points % 3)
                for i, kind in enumerate((h.SAPLING, h.WOODPILE, h.MOSQUITO, h.LOON)):
                    o = h.OBSTACLES.set(o, **{f"x{i}": round((5 + 5 * i + h.OFFSET) * unitgame.SCALE),
                                              f"kind{i}": kind})
                self.check(h, (s, o, records))

    def test_breaker(self):
        b = unit_breaker
        for screen in (b.TITLE, b.PLAYING, b.PAUSED, b.OVER, b.WON):
            s, blocks, sparks, records = b.new_game(unitgame.RECORDS.new(), screen=screen)
            sparks = sparks.with_value(b.block_path(0, 2), 3)
            self.check(b, (b.put(s, show=screen % 3, combo=2), blocks, sparks, records))

    def test_rally(self):
        r = unit_rally
        for screen in (r.TITLE, r.PLAYING, r.PAUSED, r.OVER):
            self.check(r, (r.put(r.new_match(1, 2, screen=screen), show=True, flash=4), unitgame.RECORDS.new()))

    def test_chess_leaves_its_board_for_clicks(self):
        c = unit_chess
        for screen in (c.TITLE, c.PLAYING, c.PROMOTE):
            g = c.new_game(unitgame.RECORDS.new(), mode=1, screen=screen)
            g = c.Game(c.put(g.ui, selected=12), g.history, g.moves, g.records)
            fr = frame()
            c.pixels(fr, g)
            x0, y0, square, flipped = fr.board
            self.assertTrue(0 <= x0 and x0 + 8 * square <= fr.cols and y0 + 8 * square <= fr.rows)
            self.assertFalse(flipped)

    def test_racer(self):
        game = unit_racer.Racer(1)
        for _ in range(5):
            game.step(set(), True)
        for menu, paused in ((None, False), (None, True), ((1, "normal"), False)):
            fr = frame()
            unit_racer.pixels(fr, game, True, paused, menu, unitgame.RECORDS.new(), units=paused)
            self.assertGreater(len(np.unique(fr.codes())), 20)


if __name__ == "__main__":
    unittest.main()
