"""The example games: their state, field and blocks are Units (no curses or pygame needed)."""
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import numpy  # noqa: F401  (the games draw their fields with numpy: the [games] extra)
except ImportError:
    raise unittest.SkipTest("numpy is not installed") from None

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
sys.path.insert(0, str(EXAMPLES))

import unit_breaker  # noqa: E402
import unit_cubes  # noqa: E402
import unit_racer  # noqa: E402
import unit_rally  # noqa: E402
import unitgame  # noqa: E402

from unikoodi import Unit  # noqa: E402

_saved, _tmp = None, None


def setUpModule():  # records go to a scratch folder, never the user's home
    global _saved, _tmp
    _tmp = tempfile.TemporaryDirectory()
    _saved, unitgame.RECORDS_PATH = unitgame.RECORDS_PATH, Path(_tmp.name) / "arcade.unit"


def tearDownModule():
    unitgame.RECORDS_PATH = _saved
    _tmp.cleanup()


class LayoutTests(unittest.TestCase):
    def test_fields_round_trip_through_typed_cells(self):
        layout = unitgame.Layout(n="int", flag="bool", x="pos", v=("signed", 2.0), score=("count", 4))
        s = layout.new(n=5, flag=True, x=17.25, v=-1.5, score=321)
        values = layout.read(s)
        self.assertEqual((values["n"], values["flag"], values["score"]), (5, True, 321))
        self.assertAlmostEqual(values["x"], 17.25, delta=1 / unitgame.SCALE)
        self.assertAlmostEqual(values["v"], -1.5, delta=4 / 255)
        self.assertEqual(s.kinds()["int"], 1 + unitgame.LEVELS + 4)   # n, the digits of x, score
        self.assertEqual(layout.get(layout.set(s, n=9), "n"), 5)       # an int cell holds at most 5

    def test_position_digits_are_half_a_field_path(self):
        layout = unitgame.Layout(x="pos", y="pos")
        s = layout.new(x=13 + 7 / 125, y=7 + 101 / 125)              # cell (1632, 976)
        digits = s.values(padded=False)
        xs, ys = digits[:5], digits[5:10]
        path = tuple(d for pair in zip(ys, xs) for d in pair)          # interleaved: y1 x1 y2 x2 ...
        index = int(unitgame.Y_PART[976] + unitgame.X_PART[1632])
        self.assertEqual(Unit.path_at(index, 10), path)


class FieldTests(unittest.TestCase):
    def test_canvas_makes_a_depth10_unit(self):
        canvas = unitgame.Canvas()
        canvas.rect(3, 21, 4, 22, "o")                                 # one game unit
        field = canvas.unit()
        self.assertEqual((field.depth(), len(field)), (10, 5 ** 10))
        self.assertEqual(field.text.count("o"), 125 * 125)
        self.assertEqual(field.get(Unit.path_at(int(unitgame.Y_PART[21 * 125] + unitgame.X_PART[3 * 125]), 10)), "o")
        rows = unitgame.field_rows(field)
        self.assertEqual(rows[21][3], "o")
        self.assertEqual(sum(row.count("o") for row in rows), 1)

    def test_a_game_unit_is_a_branch(self):
        start, size = unitgame.branch_span(unitgame.cell_path(3, 21))
        canvas = unitgame.Canvas()
        canvas.rect(3, 21, 4, 22, "o")
        self.assertEqual(size, 125 * 125)
        self.assertEqual(set(canvas.cells[start:start + size].tobytes()), {ord("o")})

    def test_view_drops_levels(self):
        canvas = unitgame.Canvas()
        canvas.rect(0, 0, 5, 5, "#")                                   # the first top-level branch
        view = unitgame.field_view(canvas.unit(), 4)
        self.assertEqual(view.shape, (625, 625))
        self.assertTrue((view[:125, :125] == ord("#")).all())
        self.assertFalse((view[125:, :] == ord("#")).any())

    def test_glyphs_are_bool_units(self):
        glyph = unitgame.GLYPHS["0"]
        self.assertEqual(glyph.depth(), 2)
        self.assertEqual(glyph.to_nested()[1][:4], [True, False, False, True])


class RallyTests(unittest.TestCase):
    def setUp(self):
        random.seed(1)

    def test_point_and_match(self):
        s = unit_rally.new_match(1, 3)
        s = unit_rally.put(s, wait=0, right_score=4, ball_x=0.2, ball_y=2.0, vx=-0.6, vy=0.0, left=20.0)
        s, records = unit_rally.tick((s, unitgame.RECORDS.new()), set())
        self.assertEqual(unit_rally.get(s, "screen"), unit_rally.OVER)
        self.assertEqual(unit_rally.get(s, "right_score"), 5)
        self.assertEqual(unitgame.RECORDS.get(records, "rally_wins"), 0)

    def test_paddle_returns_the_ball(self):
        s = unit_rally.new_match(2, 3)
        s = unit_rally.put(s, wait=0, ball_x=2.3, ball_y=12.0, vx=-0.6, vy=0.0, left=10.0)
        s = unit_rally.physics(s)
        self.assertGreater(unit_rally.get(s, "vx"), 0)
        self.assertEqual(unit_rally.get(s, "rally"), 1)

    def test_computer_match_finishes(self):
        s = unit_rally.new_match(0, 5)
        for _ in range(20000):
            s = unit_rally.physics(unit_rally.computer(unit_rally.computer(s, "left"), "right"))
            if unit_rally.get(s, "screen") == unit_rally.OVER:
                break
        self.assertEqual(max(unit_rally.get(s, "left_score"), unit_rally.get(s, "right_score")), 5)


class BreakerTests(unittest.TestCase):
    def setUp(self):
        random.seed(1)

    def test_blocks_unit_mirrors_the_field_tree(self):
        blocks = unit_breaker.level_blocks(0)
        self.assertEqual((blocks.depth(), len(blocks)), (3, 125))
        self.assertEqual(unit_breaker.blocks_left(blocks), 30)
        self.assertEqual(unit_breaker.block_path(13, 7), unitgame.cell_path(13, 7)[:3])
        s, _, sparks, _ = unit_breaker.new_game(None)
        field = unit_breaker.draw_field(s, blocks, sparks)
        start, size = unitgame.branch_span((0, 2, 4))                  # the block in row 4, column 2
        self.assertEqual(size, 625 * 125)
        self.assertIn("1", set(field.text[start:start + size]))

    def test_hit_and_level_clear(self):
        s, _, sparks, records = unit_breaker.new_game(unitgame.RECORDS.new())
        s = unit_breaker.put(s, stuck=False, ball_x=12.0, ball_y=6.5, vx=0.0, vy=-0.5, lives=2)
        blocks = Unit.from_values([0] * 125).with_value(unit_breaker.block_path(10, 5), 1)
        for _ in range(3):
            s, blocks, sparks, records = unit_breaker.tick((s, blocks, sparks, records), set())
        self.assertEqual(unit_breaker.get(s, "level"), 1)
        self.assertEqual(unit_breaker.get(s, "lives"), 3)
        self.assertEqual(unit_breaker.get(s, "score"), 6 + unit_breaker.LEVEL_BONUS * 2)
        self.assertEqual(unit_breaker.blocks_left(blocks), unit_breaker.blocks_left(unit_breaker.level_blocks(1)))

    def test_records_saved_as_unit_file(self):
        s, blocks, sparks, records = unit_breaker.new_game(unitgame.RECORDS.new())
        s = unit_breaker.put(s, score=99, lives=1, stuck=False, ball_x=2.0, ball_y=24.8, vy=0.5, slate=15.0)
        s, *_ = unit_breaker.tick((s, blocks, sparks, records), set())
        self.assertEqual(unit_breaker.get(s, "screen"), unit_breaker.OVER)
        self.assertTrue(unit_breaker.get(s, "new_best"))
        self.assertEqual(unitgame.RECORDS.get(unitgame.load_records(), "breaker_score"), 99)
        self.assertTrue(os.path.exists(unitgame.RECORDS_PATH))



class RacerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.game = unit_racer.Racer(seed=1, laps=1)

    def test_monitor_is_a_625_square_depth8_unit(self):
        g = self.game
        for unit in (g.track, g.monitor):
            self.assertEqual((unit.depth(), len(unit)), (8, 625 * 625))
        picture = unit_racer.monitor_picture(g.monitor, unit_racer.palette_lut())
        self.assertEqual(picture.shape, (625, 625, 3))
        self.assertEqual(len(unit_racer.PALETTE), len(unit_racer.COLOURS))   # a Colour cell each

    def test_car_position_digits_are_its_monitor_path(self):
        car = unit_racer.set_car(unit_racer.CAR.new(), x=312.4, y=101.8)
        values = car.values(padded=False)
        xs, ys = values[:5], values[5:10]                 # fifth-pixels, five base-5 digits each
        path = tuple(d for pair in zip(ys[:4], xs[:4]) for d in pair)
        self.assertEqual(path, unit_racer.pixel_path(312, 101))

    def test_processes_are_units_in_units_out(self):
        g = unit_racer.Racer(seed=1, laps=1)
        g.step({"up"})
        self.assertIsInstance(g.controls[0], Unit)
        self.assertEqual(g.controls[0].cells[:4], (True, False, False, False))
        self.assertEqual(set(g.stats), {"track", "input", "driver", "physics", "contact", "race", "render"})

    def test_a_race_on_autopilot_finishes(self):
        g = unit_racer.Racer(seed=2, laps=1)
        for _ in range(60 * unit_racer.FPS):
            g.step(set(), autopilot=True)
            if unit_racer.RACE.get(g.race, "phase") == 3:
                break
        self.assertEqual(unit_racer.RACE.get(g.race, "phase"), 3)
        self.assertTrue(all(unit_racer.CAR.get(c, "finished") for c in g.cars))
        records = g.record(unitgame.load_records())
        self.assertGreater(unitgame.RECORDS.get(records, "racer_best"), 0)


class CubesTests(unittest.TestCase):
    def setUp(self):
        self.rng = numpy.random.default_rng(7)

    def test_cube_is_a_depth6_unit_in_the_viewer_layout(self):
        a, _ = unit_cubes.seed(self.rng)
        self.assertEqual(a.depth(), 6)
        grid = unit_cubes.to_grid(a)
        self.assertEqual(unit_cubes.to_unit(grid), a)                  # grid <-> Unit round trip
        x, y, z = 5 * 1 + 3, 5 * 2 + 4, 5 * 0 + 1                    # path 1.2.0.3.4.1
        self.assertEqual(a.get((1, 2, 0, 3, 4, 1)) == "a", grid[x, y, z] == unit_cubes.A)

    def test_coupled_cubes_trade_cells_and_uncoupled_do_not(self):
        a, b = unit_cubes.seed(self.rng)
        crossed = 0
        for t in range(120):
            a, b, crossed = unit_cubes.step(a, b, True, self.rng, 60 + t)    # A's tide first
        self.assertGreater(crossed, 0)
        self.assertEqual((a.depth(), b.depth()), (6, 6))
        a, b = unit_cubes.seed(self.rng)
        for t in range(60):
            a, b, crossed = unit_cubes.step(a, b, False, self.rng, 60 + t)
        self.assertEqual(crossed, 0)
        self.assertEqual(b.text.count("a") + a.text.count("b"), 0)


if __name__ == "__main__":
    unittest.main()
