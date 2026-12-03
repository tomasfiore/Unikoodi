"""Unit Chess: positions are Units, and the rules are complete (perft against known counts)."""
import sys
import unittest
from pathlib import Path

try:
    import numpy  # noqa: F401  (examples/unitgame.py draws with numpy: the [games] extra)
except ImportError:
    raise unittest.SkipTest("numpy is not installed") from None

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "examples"))

import unit_chess as chess  # noqa: E402
import unit_morphy  # noqa: E402

from unikoodi import Unit  # noqa: E402


def perft(pos, depth):
    moves = chess.legal_moves(pos)
    return len(moves) if depth == 1 else sum(perft(chess.play(pos, m), depth - 1) for m in moves)


class PositionTests(unittest.TestCase):
    def test_position_is_a_depth3_unit(self):
        pos = chess.from_fen(chess.START)
        self.assertEqual(pos.depth(), 3)
        self.assertEqual(pos.text[:8], "RNBQKBNR")                     # a1..h1
        self.assertEqual(pos.value_at(chess.SIDE_CELL), True)         # white to move: a bool cell
        self.assertEqual([pos.value_at(chess.CASTLE_CELL + i) for i in range(4)], [True] * 4)

    def test_fen_round_trip(self):
        for fen in (chess.START, "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
                    "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3"):
            self.assertEqual(chess.to_fen(chess.from_fen(fen)), fen)


class RulesTests(unittest.TestCase):
    def test_perft(self):
        cases = [(chess.START, [20, 400, 8902]),
                 ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", [48, 2039]),
                 ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", [14, 191, 2812]),
                 ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", [6, 264])]
        for fen, counts in cases:
            pos = chess.from_fen(fen)
            self.assertEqual([perft(pos, d + 1) for d in range(len(counts))], counts, fen)

    def test_san_both_ways(self):
        pos = chess.from_fen(chess.START)
        for text in ("e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "Bxc6", "dxc6", "O-O"):
            move = chess.parse_san(pos, text)
            self.assertIsNotNone(move, text)
            self.assertEqual(chess.san(pos, move), text)
            pos = chess.play(pos, move)
        self.assertEqual(chess.parse_san(pos, "Bf8-c5"), chess.parse_san(pos, "Bc5"))   # long notation

    def test_endings(self):
        mate = chess.from_fen("r1bqkb1r/pppp1Qpp/2n2n2/4p3/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 0 4")
        self.assertEqual(chess.outcome(mate, (mate,)), ("1-0", "checkmate"))
        stalemate = chess.from_fen("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
        self.assertEqual(chess.outcome(stalemate, (stalemate,)), ("½-½", "stalemate"))
        bare = chess.from_fen("8/8/4k3/8/8/3NK3/8/8 w - - 0 1")
        self.assertEqual(chess.outcome(bare, (bare,))[1], "insufficient material")

    def test_computer_finds_mate(self):
        pos = chess.from_fen("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1")
        self.assertEqual(chess.san(pos, chess.best_move(pos, 2)), "Rd8#")

    def test_recommendations(self):
        pos = chess.from_fen("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1")
        ranked = chess.ranked_moves(pos, 2)
        self.assertEqual(chess.san(pos, ranked[0][1]), "Rd8#")
        self.assertEqual(chess.score_text(ranked[0][0]), "mate in 1")
        self.assertEqual([s for s, _ in ranked], sorted((s for s, _ in ranked), reverse=True))
        adviser = chess.Adviser(pos, (), "engine")
        for _ in range(100):
            if adviser.done:
                break
            __import__("time").sleep(0.05)
        self.assertEqual(chess.san(pos, adviser.options[0][0]), "Rd8#")
        self.assertLessEqual(len(adviser.options), chess.ADVICE)

    def test_limited_advice(self):
        h, a = {ord("h")}, {ord("a")}
        g = chess.new_game(chess.RECORDS.new(), mode=3, screen=chess.PLAYING, limited=True)
        self.assertEqual(chess.asks_left(g), chess.ALLOWANCE["engine"])
        g = chess.advise(g, h)                                          # White asks the engine
        self.assertTrue(chess.get(g.ui, "advice"))
        self.assertEqual(chess.get(g.ui, "white_engine"), chess.ALLOWANCE["engine"] - 1)
        self.assertEqual(chess.get(g.ui, "black_engine"), chess.ALLOWANCE["engine"])
        hidden = chess.advise(g, h)                                     # hiding costs nothing
        self.assertFalse(chess.get(hidden.ui, "advice"))
        self.assertEqual(chess.get(hidden.ui, "white_engine"), chess.ALLOWANCE["engine"] - 1)
        g = chess.apply(g, chess.parse_san(g.pos, "e4"))                # advice covers one move
        self.assertFalse(chess.get(g.ui, "advice"))
        g = g.but(ui=chess.put(g.ui, black_engine=0))                   # none left: H does nothing
        self.assertFalse(chess.get(chess.advise(g, h).ui, "advice"))
        g = chess.advise(g.but(ui=chess.put(g.ui, advice=True)), a)     # A puts advice away
        self.assertFalse(chess.get(g.ui, "advice"))
        unlimited = chess.advise(chess.new_game(chess.RECORDS.new(), mode=3, screen=chess.PLAYING), h)
        self.assertTrue(chess.get(unlimited.ui, "advice"))
        self.assertEqual(chess.get(unlimited.ui, "white_engine"), chess.ALLOWANCE["engine"])

    def test_pgn_reader(self):
        text = '[Event "x"]\n[White "A"]\n[Black "B"]\n\n1.e4 {best} e5 (1...c5) 2.Nf3 $1 Nc6 1/2-1/2\n'
        [(headers, moves)] = chess.read_pgn(text)
        self.assertEqual((headers["White"], moves), ("A", ["e4", "e5", "Nf3", "Nc6"]))


class MorphyBookTests(unittest.TestCase):
    def test_book_records_round_trip(self):
        pos = chess.from_fen(chess.START)
        book = {chess.key(pos): {"e2e4": 37, "g1f3": 2}}
        text = unit_morphy.book_text(book)
        self.assertEqual(len(text), 2 * unit_morphy.RECORD)
        self.assertEqual(unit_morphy.read_book(Unit(text).text), book)

    def test_features_are_antisymmetric(self):
        pos = chess.from_fen("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3")
        white, black = unit_morphy.features(pos, True), unit_morphy.features(pos, False)
        for name, w, b in zip(unit_morphy.FEATURES, white, black):
            if name != "check":
                self.assertAlmostEqual(w, -b, msg=name)


if __name__ == "__main__":
    unittest.main()
