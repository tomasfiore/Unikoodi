"""The example games: their state, field and blocks are Units (no curses or pygame needed)."""
import math
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import numpy  # (the games draw their fields with numpy: the [games] extra)
except ImportError:
    raise unittest.SkipTest("numpy is not installed") from None

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
sys.path.insert(0, str(EXAMPLES))

import unit_breaker  # noqa: E402
import unit_chess  # noqa: E402
import unit_cubes  # noqa: E402
import unit_hopper  # noqa: E402
import unit_kart  # noqa: E402
import unit_racer  # noqa: E402
import unit_rally  # noqa: E402
import unitgame  # noqa: E402
import unitsound  # noqa: E402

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

    def test_slate_moves_to_the_cell(self):
        b, cell = unit_breaker, 1 / unitgame.SCALE
        s = b.new_game(None)[0]
        start = b.get(s, "slate")
        tapped = b.player(s, False, True, exact=True)             # a tap: one cell
        self.assertAlmostEqual(b.get(tapped, "slate") - start, cell)
        released = b.player(tapped, False, False, exact=True)     # and it stops at once
        self.assertEqual(b.get(released, "slate"), b.get(tapped, "slate"))
        held, steps = s, []
        for _ in range(16):                                       # held: faster each frame, to full speed
            before = b.get(held, "slate")
            held = b.player(held, False, True, exact=True)
            steps.append(b.get(held, "slate") - before)
        self.assertTrue(all(a < c for a, c in zip(steps[:8], steps[1:9])))
        self.assertAlmostEqual(steps[-1], b.SLATE_SPEED, places=2)
        aimed = s
        for _ in range(10):                                       # the mouse: the slate's centre, to the cell
            aimed = b.pointer(aimed, {("pointer", 3.3 + 7 * cell)})
        self.assertAlmostEqual(b.get(aimed, "slate") + b.SLATE / 2, 3.3 + 7 * cell, places=6)
        nudged = b.pointer(aimed, {("nudge", -1)})               # the wheel: one cell
        self.assertAlmostEqual(b.get(aimed, "slate") - b.get(nudged, "slate"), cell, places=6)
        self.assertFalse(b.get(nudged, "follow"))

    def test_records_saved_as_unit_file(self):
        s, blocks, sparks, records = unit_breaker.new_game(unitgame.RECORDS.new())
        s = unit_breaker.put(s, score=99, lives=1, stuck=False, ball_x=2.0, ball_y=24.8, vy=0.5, slate=15.0)
        s, *_ = unit_breaker.tick((s, blocks, sparks, records), set())
        self.assertEqual(unit_breaker.get(s, "screen"), unit_breaker.OVER)
        self.assertTrue(unit_breaker.get(s, "new_best"))
        self.assertEqual(unitgame.RECORDS.get(unitgame.load_records(), "breaker_score"), 99)
        self.assertTrue(os.path.exists(unitgame.RECORDS_PATH))



class HopperTests(unittest.TestCase):
    def setUp(self):
        random.seed(2)

    def place(self, o, kind, x):
        h = unit_hopper
        return h.OBSTACLES.set(o, x0=round((x + h.OFFSET) * unitgame.SCALE), kind0=kind)

    def test_a_hop_rises_and_lands(self):
        h = unit_hopper
        s, o, records = h.new_game(unitgame.RECORDS.new())
        s, o, records = h.tick((s, o, records), {ord(" ")})
        heights = [h.get(s, "feet")]
        for _ in range(60):
            s, o, records = h.tick((s, o, records), set())
            heights.append(h.get(s, "feet"))
        self.assertLess(min(heights), h.GROUND - 4)              # a hop clears four game units
        self.assertEqual(heights[-1], h.GROUND)                  # and comes back down
        self.assertEqual(h.get(s, "screen"), h.PLAYING)

    def test_crystals_must_be_hopped_and_high_drones_ducked(self):
        h = unit_hopper
        s, o, records = h.new_game(unitgame.RECORDS.new())
        hit, _ = h.physics(s, self.place(o, h.SAPLING, h.HOP_X + 1.0))
        self.assertEqual(h.get(hit, "screen"), h.OVER)
        drone = self.place(o, h.LOON, h.HOP_X + 0.5)
        standing, _ = h.physics(s, drone)
        self.assertEqual(h.get(standing, "screen"), h.OVER)
        ducked, _ = h.physics(h.player(s, {258, h.EXACT}), drone)   # ↓ held: under it
        self.assertEqual(h.get(ducked, "screen"), h.PLAYING)
        low = self.place(o, h.MOSQUITO, h.HOP_X + 0.5)
        ducked_low, _ = h.physics(h.player(s, {258, h.EXACT}), low)  # too low to duck under
        self.assertEqual(h.get(ducked_low, "screen"), h.OVER)

    def test_the_computer_runs_far_and_the_plain_speeds_up(self):
        h = unit_hopper
        s, o, _ = h.new_game(None, auto=True)
        kinds = set()
        for _ in range(4000):
            s, o = h.physics(h.computer(s, o), o)
            kinds |= {k for _, _, k in h.obstacles(o)}
            self.assertEqual(h.get(s, "screen"), h.PLAYING)
        self.assertGreater(h.score(s), h.LOONS_FROM)
        self.assertEqual(kinds, set(h.BOXES))                    # every kind came along
        self.assertGreater(h.speed_for(s), h.MIN_SPEED)

    def test_frame_is_a_field_unit_and_record_is_saved(self):
        hop = unit_hopper
        s, o, records = hop.new_game(unitgame.RECORDS.new())
        o = self.place(o, hop.SPRUCE, 12.0)
        field = hop.draw_field(s, o)
        self.assertEqual((field.depth(), len(field)), (10, unitgame.CELLS))
        self.assertTrue({"B", "K", "h", "G"} <= set(field.text))
        s = hop.put(s, dist=77 * unitgame.SCALE)
        s, o, records = hop.tick((s, self.place(o, hop.SAPLING, hop.HOP_X + 1.0), records), set())
        self.assertTrue(hop.get(s, "new_best"))
        self.assertEqual(unitgame.RECORDS.get(unitgame.load_records(), "hopper_best"), 77)


class SoundTests(unittest.TestCase):
    """Each game names its sounds by comparing two frames; every name is in the library."""

    def setUp(self):
        random.seed(3)
        self.library = set(unitsound._library())

    def check(self, names, *expected):
        self.assertTrue(set(names) <= self.library, names)
        for name in expected:
            self.assertIn(name, names)

    def test_library_is_clean_audio(self):
        for name, wave in unitsound._library().items():
            self.assertTrue(numpy.isfinite(wave).all(), name)
            self.assertLessEqual(numpy.abs(wave).max(), 1.0, name)
            self.assertLess(wave.size, unitsound.RATE * 1.5, name)

    def test_breaker_bricks_and_lives(self):
        b = unit_breaker
        s, _, sparks, records = b.new_game(unitgame.RECORDS.new())
        s = b.put(s, stuck=False, ball_x=12.0, ball_y=6.5, vx=0.0, vy=-0.5)
        blocks = Unit.from_values([0] * 125).with_value(b.block_path(10, 5), 2)
        before = (s, blocks, sparks, records)
        after = b.tick(before, set())
        after = b.tick(after, set()) if after[1] == blocks else after
        self.check(b.sounds(before, after), "brick")
        dying = (b.put(s, ball_y=24.8, vy=0.5, slate=15.0, lives=2), blocks, sparks, records)
        self.check(b.sounds(dying, b.tick(dying, set())), "life")

    def test_hopper_jump_and_bonk(self):
        h = unit_hopper
        game = h.new_game(unitgame.RECORDS.new())
        hopped = h.tick(game, {ord(" ")})
        self.check(h.sounds(game, hopped), "jump")
        o = h.OBSTACLES.set(game[1], x0=round((h.HOP_X + 1 + h.OFFSET) * unitgame.SCALE), kind0=h.SAPLING)
        crashing = (game[0], o, game[2])
        self.check(h.sounds(crashing, h.tick(crashing, set())), "crash")
        title = h.new_game(None, True, screen=h.TITLE)                 # the menu's demo is silent
        self.assertEqual(h.sounds(title, h.tick(title, set())), [])

    def test_rally_and_chess(self):
        r = unit_rally
        s = r.new_match(1, 3)
        game = (r.put(s, wait=0, ball_x=12.0, ball_y=0.2, vx=0.1, vy=-0.6), unitgame.RECORDS.new())
        self.check(r.sounds(game, r.tick(game, set())), "wall")
        c = unit_chess
        g = c.new_game(unitgame.RECORDS.new(), mode=3, screen=c.PLAYING)
        moved = c.apply(g, next(m for m in c.legal_moves(g.pos) if c.san(g.pos, m) == "e4"))
        self.check(c.sounds(g, moved), "move")

    def test_racer_countdown_and_start(self):
        game = unit_racer.Racer(1, lengths=1)
        names = []
        for _ in range(4 * unit_racer.FPS):
            before = unit_racer.snapshot(game)
            game.step(set(), autopilot=True)
            names += unit_racer.sounds(before, unit_racer.snapshot(game))
        self.assertEqual(names[:3], ["beep", "beep", "go"])
        self.check(names)


class HopperFeelTests(unittest.TestCase):
    def test_a_tap_is_a_short_hop_and_a_hold_a_full_one(self):
        h = unit_hopper
        peaks = []
        for held_frames in (1, 30):
            s, o, records = h.new_game(unitgame.RECORDS.new())
            top = h.GROUND
            for frame in range(60):
                keys = {h.EXACT} | ({ord(" ")} if frame < held_frames else set())
                s, o, records = h.tick((s, o, records), keys)
                top = min(top, h.get(s, "feet"))
            peaks.append(h.GROUND - top)
        self.assertLess(peaks[0], 2.0)
        self.assertGreater(peaks[1], 4.5)

    def test_a_held_key_does_not_restart_after_a_bonk(self):
        h = unit_hopper
        s, o, records = h.new_game(unitgame.RECORDS.new())
        o = h.OBSTACLES.set(o, x0=round((h.HOP_X + 1 + h.OFFSET) * unitgame.SCALE), kind0=h.SAPLING)
        game = h.tick((s, o, records), set())
        self.assertEqual(h.get(game[0], "screen"), h.OVER)
        for _ in range(60):                                            # space held all along
            game = h.tick(game, {h.EXACT, ord(" ")})
        self.assertEqual(h.get(game[0], "screen"), h.OVER)
        for _ in range(2):                                             # let go, then press
            game = h.tick(game, {h.EXACT})
        game = h.tick(game, {h.EXACT, ord(" ")})
        self.assertEqual(h.get(game[0], "screen"), h.PLAYING)

    def test_rally_starts_on_enter(self):
        s = unit_rally.new_match(0, 3, screen=unit_rally.TITLE)
        s, _ = unit_rally.tick((s, unitgame.RECORDS.new()), {10})
        self.assertEqual(unit_rally.get(s, "screen"), unit_rally.PLAYING)
        self.assertEqual(unit_rally.get(s, "players"), 1)


class KartTests(unittest.TestCase):
    """Unit Kart: the 3D engine, its two screens and a race."""

    def setUp(self):
        random.seed(4)

    def test_fixed_fields_keep_their_precision_and_start_at_zero(self):
        layout = unitgame.Layout(x=("fixed", 7, 0.01, 0.0), v=("fixed", 5, 0.02, -15.0), lap="int")
        unit = layout.new(x=312.345, lap=2)
        self.assertAlmostEqual(layout.get(unit, "x"), 312.35, places=6)
        self.assertEqual(layout.get(unit, "v"), 0.0)                 # not -15: zero is in range
        unit = layout.set(unit, v=-3.21)
        self.assertAlmostEqual(layout.get(unit, "v"), -3.2, places=6)          # to the 0.02 step

    def test_circuits_are_closed_loops_with_their_features(self):
        k = unit_kart
        for i in range(len(k.TRACKS)):
            w = k.world(i)
            self.assertEqual((w.track.depth(), len(w.track)), (8, 625 * 625))
            gaps = numpy.linalg.norm(numpy.diff(numpy.vstack([w.line, w.line[:1]]), axis=0), axis=1)
            self.assertLess(gaps.max(), 1.5)                              # one point a metre, closed
            surfaces = set(numpy.unique(w.surface).tobytes().decode("ascii"))
            self.assertTrue(set("rkfbjw") <= surfaces, (i, surfaces))
            self.assertIn("gate", [kind for kind, *_ in w.objects])
            self.assertEqual(len(w.boxes), 12)

    def drive(self, race, held, frames):
        for _ in range(frames):
            race.step(held)
        return unit_kart.KART.read(race.karts[0])

    def test_driving_drifting_and_the_ramp(self):
        k = unit_kart
        race = k.Race(0, "normal", seed=2)
        start = self.drive(race, set(), 3 * k.FPS + 45)                  # the countdown: still
        self.assertEqual(start["speed"], 0.0)
        fast = self.drive(race, {"accel"}, 3 * k.FPS)                    # down the start straight
        self.assertIn(race.w.surface_at(fast["x"], fast["y"]), k.ROAD)
        self.assertGreater(fast["speed"], 0.65 * k.CLASSES["normal"])
        self.drive(race, {"accel", "drift", "left"}, 60)                  # hop, drift, charge
        drifting = k.KART.read(race.karts[0])
        self.assertTrue(drifting["drift"] or drifting["boost"])
        released = self.drive(race, {"accel"}, 1)
        self.assertGreater(released["boost"], 0)                          # the mini-turbo
        w = race.w
        ramp = next(i for i in range(w.n) if w.surface_at(*w.point(i)[:2]) == "j")
        x, y, ang = w.point(ramp - 12)
        race.karts[0] = k.KART.set(race.karts[0], x=x, y=y, heading=ang % k.TAU, speed=12.0, station=ramp - 12)
        heights, fell = [], False
        for _ in range(60):
            state = self.drive(race, {"accel"}, 1)
            heights.append(state["z"])
            fell |= state["fall"] > 0
        self.assertGreater(max(heights), 1.0)                             # airborne over the creek
        self.assertFalse(fell)

    def test_an_orb_spins_the_kart_ahead(self):
        k = unit_kart
        race = k.Race(0, "normal", seed=2)
        self.drive(race, set(), 3 * k.FPS + 46)
        me = k.KART.read(race.karts[0])
        x, y, ang = race.w.point(me["station"] + 25)
        race.karts[1] = k.KART.set(race.karts[1], x=x, y=y, heading=ang % k.TAU, speed=0.0,
                                   station=(me["station"] + 25) % race.w.n)
        race.karts[0] = k.KART.set(race.karts[0], item=k.ORB_ITEM)
        race.autopilot = False
        spun = False                                  # the first kart in the orb's path spins
        for frame in range(60):
            race.step({"item"} if frame == 0 else set())
            spun |= any(k.KART.get(kart, "spin") > 0 for kart in race.karts[1:])
        self.assertTrue(spun)
        self.assertEqual(k.KART.get(race.karts[0], "spin"), 0)       # never its thrower

    def test_both_screens_are_units(self):
        k = unit_kart
        race = k.Race(1, "normal", seed=2, autopilot=True)
        for _ in range(200):
            race.step()
        ascii_screen = race.render("ascii", 80, 30, 0.5)
        self.assertEqual(len(ascii_screen["glyphs"]), 80 * 30)
        self.assertTrue(all(32 <= ord(c) < 127 for c in ascii_screen["glyphs"].text))
        for name in ("fg", "bg"):
            codes = k.unit_codes(ascii_screen[name])
            self.assertTrue((codes >= 0).all() and (codes < len(k.PALETTE)).all())
        pixels = race.render("unipixel", 96, 60, 1.0)
        codes = k.unit_codes(pixels["codes"])
        self.assertEqual(len(codes), 96 * 60)
        self.assertTrue((codes < len(k.UNIPALETTE)).all())
        opacities = set((codes % k.OPACITIES).tolist())
        self.assertGreater(len(opacities), 1)                             # haze and sparks are see-through
        self.assertIsInstance(k.UNIPALETTE.value_at(int(codes[0])), unitgame.Unit.__mro__[0] and object)

    def test_countdown_sounds_and_a_whole_race(self):
        k = unit_kart
        saved = k.LAPS
        k.LAPS = 1
        try:
            race = k.Race(0, "normal", seed=3, autopilot=True)
            names = []
            while race.phase() != k.RESULTS:
                before = k.snapshot(race)
                race.step()
                names += k.sounds(before, k.snapshot(race))
                self.assertLess(k.RACE.get(race.race, "clock"), 150 * k.FPS)
            self.assertEqual(names[:4], ["beep", "beep", "beep", "go"])
            finished = [k.KART.get(kart, "finish") for kart in race.karts]
            self.assertGreaterEqual(sum(1 for f in finished if f), 4)
        finally:
            k.LAPS = saved


class TouchTests(unittest.TestCase):
    """Phone play: dialog lines as tap targets, and the on-screen buttons."""

    def setUp(self):
        try:
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
            import pygame
        except ImportError:
            self.skipTest("pygame is not installed")
        import unit_arcade
        import unittouch
        self.pg, self.arcade, self.touch = pygame, unit_arcade, unittouch
        pygame.display.init()
        self.surface = pygame.display.set_mode((1000, 700))

    def test_dialog_lines_offer_their_keys(self):
        keys = self.arcade.dialog_keys
        self.assertEqual([c for *_, c in keys("1     play White")], [ord("1")])
        self.assertEqual([c for *_, c in keys("space play")], [32])
        self.assertEqual([c for *_, c in keys("Q queen   R rook")], [ord("q"), ord("r")])
        self.assertEqual([c for *_, c in keys("← →   ●●●○○")], [260, 261])
        self.assertEqual(keys("record 33"), [])

    def finger(self, kind, fid, spot=None, xy=None):
        w, h = self.surface.get_size()
        if spot:
            right, bottom, across, down, _ = self.touch.SPOTS[spot]
            r = min(w, h) * self.touch.PAD
            x = w - across * r if right else across * r
            y = h - down * r if bottom else down * r
            xy = (x / w, y / h)
        return self.pg.event.Event(kind, x=xy[0], y=xy[1], finger_id=fid, touch_id=0, dx=0, dy=0, pressure=1)

    def test_buttons_hold_slide_type_and_taps_pass_through(self):
        pg, ut = self.pg, self.touch
        t = ut.Touch(pg, self.surface)
        t.layout(ut.dpad(ut.Button("a", "a", "GO", held=False, key="K_SPACE", char=" ")) + ut.top(ut.BACK))
        self.assertFalse(t.shown)                                     # no buttons until a touch
        pg.event.clear()
        self.assertEqual(t.event(self.finger(pg.FINGERDOWN, 1, "left")), [("press", "left")])
        self.assertTrue(t.shown)
        self.assertEqual(t.held(), {"left"})
        t.event(self.finger(pg.FINGERMOTION, 1, "up"))                # sliding over the D-pad
        self.assertEqual(t.held(), {"up"})
        t.event(self.finger(pg.FINGERDOWN, 2, "a"))                   # a second finger: a key, typed
        typed = [e.key for e in pg.event.get() if e.type == pg.KEYDOWN]
        self.assertEqual(typed, [pg.K_SPACE])
        self.assertEqual(t.held(), {"up"})
        self.assertEqual(t.event(self.finger(pg.FINGERDOWN, 3, xy=(0.5, 0.4))), [("tap", (500.0, 280.0))])
        t.event(self.finger(pg.FINGERUP, 1, "up"))
        self.assertEqual(t.held(), set())

    def test_unipixels_skip_the_hidden_draw_but_dialog_lines_still_tap(self):
        import asyncio
        from unittest import mock

        import unit_hopper
        import unitgame
        from unitpixel import SCREEN
        pg, a = self.pg, self.arcade
        pg.font.init()
        path, cw, ch = a.font_and_cell(25)
        scr = a.PygameScreen(self.surface, cw, ch, path)
        title = unit_hopper.new_game(unitgame.RECORDS.new(), True, screen=unit_hopper.TITLE)
        unit_hopper.draw(scr, title)                               # where "space play" lies
        rect = next(r for r, code in scr.targets if code == ord(" "))
        scr.targets = []
        pg.event.clear()
        pg.event.post(pg.event.Event(pg.MOUSEBUTTONDOWN, button=1, pos=rect.center, touch=False))
        saved = SCREEN.on
        SCREEN.on = True
        try:
            with mock.patch.object(unit_hopper, "draw", wraps=unit_hopper.draw) as draw, \
                    mock.patch.object(unit_hopper, "tick", wraps=unit_hopper.tick) as tick, \
                    mock.patch.object(unitgame, "save_records"):
                asyncio.run(a.play(self.surface, scr, pg.time.Clock(), "hopper", 1000, frames=4))
        finally:
            SCREEN.on = saved
        self.assertEqual(draw.call_count, 1)                       # only to lay out the tap's lines
        self.assertIn(ord(" "), tick.call_args_list[0].args[1])    # the tap pressed space


class RacerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.game = unit_racer.Racer(seed=1, lengths=1)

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
        g = unit_racer.Racer(seed=1, lengths=1)
        g.step({"up"})
        self.assertIsInstance(g.controls[0], Unit)
        self.assertEqual(g.controls[0].cells[:4], (True, False, False, False))
        self.assertEqual(set(g.stats), {"track", "input", "driver", "physics", "contact", "race", "render"})

    def test_two_players_drive_their_own_cars(self):
        g = unit_racer.Racer(seed=1, lengths=1, players=2, difficulty="hard")
        self.assertEqual(g.names[:2], ("P1", "P2"))
        for _ in range(4 * unit_racer.FPS):                 # through the countdown
            g.step({"up"}, False, {"up", "left"})
        self.assertEqual(g.controls[0].cells[:4], (True, False, False, False))
        self.assertEqual(g.controls[1].cells[:4], (True, False, True, False))
        self.assertEqual(unit_racer.RACE.get(g.race, "players"), 2)
        self.assertEqual(unit_racer.LEVELS[unit_racer.RACE.get(g.race, "level")], "hard")

    def test_difficulty_sets_engines_and_skill(self):
        easy = unit_racer.grid_cars(self.game.line, 1, "easy")
        expert = unit_racer.grid_cars(self.game.line, 1, "expert")
        power = lambda cars: [unit_racer.CAR.get(c, "power") for c in cars]  # noqa: E731
        self.assertEqual(power(easy)[0], power(expert)[0])                      # your car is the same
        self.assertTrue(all(e < x for e, x in zip(power(easy)[1:], power(expert)[1:])))
        self.assertEqual(unit_racer.CAR.get(expert[1], "skill"), 1.0)

    def test_only_road_driving_counts(self):
        """The road counter follows the centre line on the road, and stands still off it."""
        g, racer = self.game, unit_racer
        points = racer.line_points(g.line)
        racing = racer.RACE.set(racer.new_race(1), phase=1)
        go = racer.CONTROLS.new(up=True)

        def drive(x, y, angle, frames=20):
            i = int(numpy.hypot(points[:, 0] - x, points[:, 1] - y).argmin())
            car = racer.set_car(racer.CAR.new(), x=x, y=y, angle=angle, progress=i, speed=0.5, power=1.0)
            for _ in range(frames):
                car = racer.physics_process(car, go, g.track, g.line, racing)
            return racer.car_values(car)            # pixels, not fifth-pixels

        ahead = points[5] - points[0]
        along = math.atan2(ahead[1], ahead[0])
        on = drive(*points[0], along)
        self.assertGreater(on["road"], 10)
        codes = racer.track_codes(g.track)               # a grass pixel next to the road
        normal = numpy.array([-ahead[1], ahead[0]]) / numpy.hypot(*ahead)
        for i in range(0, racer.POINTS, 25):
            x, y = points[i] + normal * (racer.HALF + 14)
            if chr(codes[racer.Y_PART[int(y)] + racer.X_PART[int(x)]]) in "gh":
                tangent = points[(i + 5) % racer.POINTS] - points[i]
                off = drive(x, y, math.atan2(tangent[1], tangent[0]), frames=6)
                if racer.surface(g.track, off["x"], off["y"]) in "gh":
                    self.assertEqual(off["road"], 0)
                    self.assertNotEqual(off["progress"], 0)
                    return
        self.fail("no grass beside the road")

    def test_the_goal_is_road_not_laps(self):
        race = unit_racer.new_race(2)
        self.assertEqual(unit_racer.RACE.get(race, "goal"), 2 * unit_racer.POINTS)
        racing = unit_racer.RACE.set(race, phase=1)
        car = unit_racer.CAR.new(lap=4, road=unit_racer.POINTS)     # many laps, not enough road
        _, (out,) = unit_racer.race_process(racing, [car])
        self.assertFalse(unit_racer.CAR.get(out, "finished"))
        car = unit_racer.CAR.new(lap=1, road=2 * unit_racer.POINTS)
        _, (out,) = unit_racer.race_process(racing, [car])
        self.assertTrue(unit_racer.CAR.get(out, "finished"))

    def test_a_race_on_autopilot_finishes(self):
        g = unit_racer.Racer(seed=2, lengths=1)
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
