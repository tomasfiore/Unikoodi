"""Unit Chess: chess in which every position is a Unit.

* A **position** is one depth-3 Unit of 125 cells. Cells 0-63 are the squares a1..h8 (rank
  by rank) as characters: ``PNBRQK`` white, ``pnbrqk`` black, ``.`` empty. The rest are
  typed cells: side to move (bool), the four castling rights (bools), the en-passant file
  and the move clocks (base-5 digit cells). ``to_fen`` / ``from_fen`` convert.
* A **move** makes a new position Unit; the game's history is a tuple of them, and a
  position repeats when the Unit of its first 71 cells (board, side, rights, en passant)
  repeats.
* The interface state (cursor, selection, mode, level) is a Unit of typed cells too, as in
  the other games; the records live in the shared records Unit.

The rules are complete: castling, en passant, promotion, check, checkmate, stalemate, the
fifty-move rule, threefold repetition and insufficient material. The computer searches with
alpha-beta and captures-only quiescence in a background thread, at five strengths.
Master games downloaded by scripts/download_chess.py can be replayed move by move.

    python examples/unit_chess.py              # menu
    python examples/unit_chess.py --demo       # the computer plays itself, printed
    python examples/unit_arcade.py chess       # in the graphical window

Keys: arrows + Enter/space (or the mouse) to move, X deselects, T takes back, F flips the
board, U shows the position Unit, Q goes back to the menu / quits; in replays ←/→ step and
N loads another game. H turns on recommendations: on your turn the adviser (the engine, or
Morphy after A) suggests its best three moves, drawn as numbered arrows; play one with 1-3,
or make your own move. L on the menu limits the advice: each player may ask the engine and
Morphy a set number of times a game (ALLOWANCE, 5 each), and each H then covers one move.
"""
from __future__ import annotations

import argparse
import math
import random
import re
import sys
import threading
import time
from pathlib import Path

import numpy as np
from unitgame import RECORDS, WEB, Layout, load_records, pressed, run, save_records
from unitpixel import BLUE, CYAN, GREEN, MAGENTA, RED, SHADOW, TEXT, WHITE, YELLOW

from unikoodi import Unit
from unikoodi.cells import encode_v1

START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
SIDE_CELL, CASTLE_CELL, EP_CELL, HALF_CELL, FULL_CELL = 64, 65, 69, 71, 74
KEY_CELLS = 71                       # board + side + castling + en passant: what repeats
FILES = "abcdefgh"
VALUE = {"P": 100, "N": 320, "B": 330, "R": 500, "Q": 900, "K": 0}


# ---------------------------------------------------------------------------
# Position Units
# ---------------------------------------------------------------------------

def _digits(n: int, width: int) -> list:
    """n as `width` base-5 digit cells, most significant first."""
    out = []
    for _ in range(width):
        n, d = divmod(n, 5)
        out.append(d)
    return out[::-1]


def _number(cells, at: int, width: int) -> int:
    n = 0
    for d in cells[at:at + width]:
        n = n * 5 + d
    return n


def make_position(board: str, white: bool, castling: str, ep_file: int, half: int, full: int) -> Unit:
    """board: 64 characters a1..h8; castling: some of "KQkq"; ep_file: 0 none, else file + 1.

    The cells: 64 one-character words (the squares), a bool (white to move), four bools
    (castling rights) and base-5 digit ints (en passant file, halfmove clock, move number).
    """
    return Unit.from_values([*board, white, *(c in castling for c in "KQkq"), *_digits(ep_file, 2),
                             *_digits(min(half, 124), 3), *_digits(min(full, 3124), 5)])


def parse(pos: Unit) -> tuple:
    """(board, white, castling, ep square or -1, halfmove, fullmove)."""
    t = pos.cells
    castling = "".join(c for c, right in zip("KQkq", t[CASTLE_CELL:CASTLE_CELL + 4]) if right)
    white = t[SIDE_CELL]
    ep_file = _number(t, EP_CELL, 2)
    ep = (ep_file - 1) + (40 if white else 16) if ep_file else -1
    return "".join(t[:64]), white, castling, ep, _number(t, HALF_CELL, 3), _number(t, FULL_CELL, 5)


def from_fen(fen: str) -> Unit:
    placement, side, castling, ep, half, full = (fen.split() + ["-", "-", "0", "1"])[:6]
    rows = []
    for row in placement.split("/"):
        rows.append(re.sub(r"\d", lambda m: "." * int(m.group()), row))
    board = "".join(reversed(rows))                  # rank 1 first
    ep_file = 0 if ep == "-" else FILES.index(ep[0]) + 1
    return make_position(board, side == "w", castling.replace("-", ""), ep_file, int(half), int(full))


def to_fen(pos: Unit) -> str:
    board, white, castling, ep, half, full = parse(pos)
    rows = []
    for rank in range(7, -1, -1):
        row = board[rank * 8:rank * 8 + 8]
        rows.append(re.sub(r"\.+", lambda m: str(len(m.group())), row))
    ep_text = "-" if ep < 0 else FILES[ep % 8] + str(ep // 8 + 1)
    return f"{'/'.join(rows)} {'w' if white else 'b'} {castling or '-'} {ep_text} {half} {full}"


def key(pos: Unit) -> str:
    """The cells that make a position repeat (board, side, castling, en passant), as a string."""
    return "".join(map(encode_v1, pos.cells[:KEY_CELLS]))


# ---------------------------------------------------------------------------
# Moves
# ---------------------------------------------------------------------------

def _tables():
    knight, king, rays = [], [], []
    jumps = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)]
    steps = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
    for s in range(64):
        f, r = s % 8, s // 8
        knight.append([(r + dr) * 8 + f + df for df, dr in jumps if 0 <= f + df < 8 and 0 <= r + dr < 8])
        king.append([(r + dr) * 8 + f + df for df, dr in steps if 0 <= f + df < 8 and 0 <= r + dr < 8])
        square_rays = []
        for df, dr in steps:
            ray, ff, rr = [], f + df, r + dr
            while 0 <= ff < 8 and 0 <= rr < 8:
                ray.append(rr * 8 + ff)
                ff, rr = ff + df, rr + dr
            square_rays.append(ray)
        rays.append(square_rays)
    return knight, king, rays


KNIGHT, KING, RAYS = _tables()          # rays 0-3 straight, 4-7 diagonal


def attacked(board: str, s: int, by_white: bool) -> bool:
    f, r = s % 8, s // 8
    if by_white:
        if r > 0 and ((f > 0 and board[s - 9] == "P") or (f < 7 and board[s - 7] == "P")):
            return True
        knight, king, straight, diagonal = "N", "K", "RQ", "BQ"
    else:
        if r < 7 and ((f > 0 and board[s + 7] == "p") or (f < 7 and board[s + 9] == "p")):
            return True
        knight, king, straight, diagonal = "n", "k", "rq", "bq"
    if any(board[t] == knight for t in KNIGHT[s]) or any(board[t] == king for t in KING[s]):
        return True
    for d, ray in enumerate(RAYS[s]):
        sliders = straight if d < 4 else diagonal
        for t in ray:
            p = board[t]
            if p != ".":
                if p in sliders:
                    return True
                break
    return False


def in_check(board: str, white: bool) -> bool:
    k = board.find("K" if white else "k")
    return k >= 0 and attacked(board, k, not white)


def pseudo_moves(board: str, white: bool, castling: str, ep: int) -> list:
    moves = []
    own = str.isupper if white else str.islower
    for s, p in enumerate(board):
        if p == "." or not own(p):
            continue
        kind = p.upper()
        if kind == "P":
            step, start, last = (8, 1, 7) if white else (-8, 6, 0)
            f, r = s % 8, s // 8
            t = s + step
            if 0 <= t < 64 and board[t] == ".":
                moves += [(s, t, q) for q in ("QRBN" if t // 8 == last else ("",))]
                if r == start and board[t + step] == ".":
                    moves.append((s, t + step, ""))
            for df in (-1, 1):
                if 0 <= f + df < 8:
                    t = s + step + df
                    if 0 <= t < 64 and ((board[t] != "." and not own(board[t])) or t == ep):
                        moves += [(s, t, q) for q in ("QRBN" if t // 8 == last else ("",))]
        elif kind == "N" or kind == "K":
            for t in (KNIGHT if kind == "N" else KING)[s]:
                if board[t] == "." or not own(board[t]):
                    moves.append((s, t, ""))
            if kind == "K":
                home, side_k, side_q = (4, "K", "Q") if white else (60, "k", "q")
                if s == home and not attacked(board, home, not white):
                    if side_k in castling and board[home + 1] == board[home + 2] == "." \
                            and not attacked(board, home + 1, not white) and not attacked(board, home + 2, not white):
                        moves.append((home, home + 2, ""))
                    if side_q in castling and board[home - 1] == board[home - 2] == board[home - 3] == "." \
                            and not attacked(board, home - 1, not white) and not attacked(board, home - 2, not white):
                        moves.append((home, home - 2, ""))
        else:
            dirs = range(4) if kind == "R" else range(4, 8) if kind == "B" else range(8)
            for d in dirs:
                for t in RAYS[s][d]:
                    q = board[t]
                    if q == ".":
                        moves.append((s, t, ""))
                    else:
                        if not own(q):
                            moves.append((s, t, ""))
                        break
    return moves


def play(pos: Unit, move: tuple) -> Unit:
    """The position Unit after `move` = (from, to, promotion letter or "")."""
    board, white, castling, ep, half, full = parse(pos)
    frm, to, promo = move
    b = list(board)
    piece, captured = b[frm], b[to]
    kind = piece.upper()
    if kind == "P" and to == ep and captured == ".":            # en passant
        b[to - 8 if white else to + 8] = "."
        captured = "p" if white else "P"
    if kind == "K" and abs(to - frm) == 2:                      # castling: the rook jumps too
        rook_from, rook_to = (frm + 3, frm + 1) if to > frm else (frm - 4, frm - 1)
        b[rook_to], b[rook_from] = b[rook_from], "."
    b[to], b[frm] = (promo if white else promo.lower()) if promo else piece, "."
    for square, right in ((4, "KQ"), (60, "kq"), (0, "Q"), (7, "K"), (56, "q"), (63, "k")):
        if frm == square or to == square:
            castling = "".join(c for c in castling if c not in right)
    ep_file = frm % 8 + 1 if kind == "P" and abs(to - frm) == 16 else 0
    half = 0 if kind == "P" or captured != "." else half + 1
    return make_position("".join(b), not white, castling, ep_file, half, full + (0 if white else 1))


def legal_moves(pos: Unit) -> list:
    board, white, castling, ep, _, _ = parse(pos)
    return [m for m in pseudo_moves(board, white, castling, ep) if not in_check(play(pos, m).text[:64], white)]


def uci(move: tuple) -> str:
    frm, to, promo = move
    return f"{FILES[frm % 8]}{frm // 8 + 1}{FILES[to % 8]}{to // 8 + 1}{promo.lower()}"


def san(pos: Unit, move: tuple, legal: list | None = None) -> str:
    board, white, *_ = parse(pos)
    legal = legal if legal is not None else legal_moves(pos)
    frm, to, promo = move
    piece = board[frm].upper()
    if piece == "K" and abs(to - frm) == 2:
        text = "O-O" if to > frm else "O-O-O"
    else:
        capture = board[to] != "." or (piece == "P" and to % 8 != frm % 8)
        square = FILES[to % 8] + str(to // 8 + 1)
        if piece == "P":
            text = (FILES[frm % 8] + "x" if capture else "") + square + (f"={promo}" if promo else "")
        else:
            rivals = [m for m in legal if m[1] == to and m[0] != frm and board[m[0]].upper() == piece]
            extra = ""
            if rivals:
                if all(m[0] % 8 != frm % 8 for m in rivals):
                    extra = FILES[frm % 8]
                elif all(m[0] // 8 != frm // 8 for m in rivals):
                    extra = str(frm // 8 + 1)
                else:
                    extra = FILES[frm % 8] + str(frm // 8 + 1)
            text = piece + extra + ("x" if capture else "") + square
    after = play(pos, move)
    if in_check(after.text[:64], not white):
        text += "#" if not legal_moves(after) else "+"
    return text


_LONG = re.compile(r"^[KQRBNP]?([a-h][1-8])[-x:]?([a-h]?[1-8])(?:=?([QRBNqrbn]))?(?:e\.?p\.?)?$")


def parse_san(pos: Unit, text: str):
    """The legal move a SAN string ("Nf3", "exd5", "O-O") or long algebraic one ("Ng1-f3",
    "e4xd5", "e7-e8=Q") names, or None."""
    clean = re.sub(r"[+#!?]+$", "", text.replace("0-0-0", "O-O-O").replace("0-0", "O-O"))
    legal = legal_moves(pos)
    long = _LONG.match(clean)
    if long and clean not in ("O-O", "O-O-O"):
        frm = FILES.index(long.group(1)[0]) + 8 * (int(long.group(1)[1]) - 1)
        target = long.group(2) if len(long.group(2)) == 2 else long.group(1)[0] + long.group(2)  # "h7-8"
        to = FILES.index(target[0]) + 8 * (int(target[1]) - 1)
        promo = (long.group(3) or "").upper()
        for m in legal:
            if m[0] == frm and m[1] == to and m[2] == (promo or ("Q" if m[2] else "")):
                return m
    for m in legal:
        if re.sub(r"[+#]$", "", san(pos, m, legal)) == clean:
            return m
    return None


def outcome(pos: Unit, history: tuple):
    """None while the game goes on, else (result, reason)."""
    board, white, _, _, half, _ = parse(pos)
    if not legal_moves(pos):
        if in_check(board, white):
            return ("0-1" if white else "1-0"), "checkmate"
        return "½-½", "stalemate"
    if half >= 100:
        return "½-½", "fifty-move rule"
    if sum(1 for h in history if key(h) == key(pos)) >= 3:
        return "½-½", "threefold repetition"
    pieces = sorted(p for p in board if p not in ".Kk")
    if not pieces or pieces in (["B"], ["N"], ["b"], ["n"]):
        return "½-½", "insufficient material"
    return None


# ---------------------------------------------------------------------------
# The computer
# ---------------------------------------------------------------------------

def _table(rows: str) -> list:
    """An 8 x 8 bonus table written rank 8 first (as a board is seen by White) -> a1..h8."""
    values = [int(v) for v in rows.split()]
    return [values[(7 - s // 8) * 8 + s % 8] for s in range(64)]


BONUS = {  # centipawns for a white piece on each square; mirrored for Black
    "P": _table("""0 0 0 0 0 0 0 0  60 60 60 60 60 60 60 60  20 20 30 40 40 30 20 20  8 8 15 30 30 15 8 8
                   2 2 8 25 25 8 2 2  4 -2 -6 4 4 -6 -2 4  4 8 8 -20 -20 8 8 4  0 0 0 0 0 0 0 0"""),
    "N": _table("""-50 -35 -25 -25 -25 -25 -35 -50  -35 -15 0 5 5 0 -15 -35  -25 5 12 18 18 12 5 -25
                   -25 5 18 24 24 18 5 -25  -25 0 18 24 24 18 0 -25  -25 5 12 15 15 12 5 -25
                   -35 -15 0 5 5 0 -15 -35  -50 -35 -25 -25 -25 -25 -35 -50"""),
    "B": _table("""-20 -10 -10 -10 -10 -10 -10 -20  -10 0 0 0 0 0 0 -10  -10 0 5 10 10 5 0 -10
                   -10 5 5 12 12 5 5 -10  -10 0 12 12 12 12 0 -10  -10 10 10 10 10 10 10 -10
                   -10 8 0 0 0 0 8 -10  -20 -10 -12 -10 -10 -12 -10 -20"""),
    "R": _table("""0 0 0 0 0 0 0 0  10 15 15 15 15 15 15 10  -5 0 0 0 0 0 0 -5  -5 0 0 0 0 0 0 -5
                   -5 0 0 0 0 0 0 -5  -5 0 0 0 0 0 0 -5  -5 0 0 0 0 0 0 -5  0 0 3 8 8 3 0 0"""),
    "Q": _table("""-20 -10 -10 -5 -5 -10 -10 -20  -10 0 0 0 0 0 0 -10  -10 0 5 5 5 5 0 -10
                   -5 0 5 5 5 5 0 -5  -5 0 5 5 5 5 0 -5  -10 3 5 5 5 5 0 -10  -10 0 3 0 0 0 0 -10
                   -20 -10 -10 -5 -5 -10 -10 -20"""),
    "K": _table("""-30 -40 -40 -50 -50 -40 -40 -30  -30 -40 -40 -50 -50 -40 -40 -30
                   -30 -40 -40 -50 -50 -40 -40 -30  -30 -40 -40 -50 -50 -40 -40 -30
                   -20 -30 -30 -40 -40 -30 -30 -20  -10 -20 -20 -20 -20 -20 -20 -10
                   15 15 -5 -10 -10 -5 15 15  20 35 12 -5 0 8 35 20"""),
    "E": _table("""-40 -25 -15 -10 -10 -15 -25 -40  -25 -8 5 10 10 5 -8 -25  -15 5 20 25 25 20 5 -15
                   -10 10 25 30 30 25 10 -10  -10 10 25 30 30 25 10 -10  -15 5 20 25 25 20 5 -15
                   -25 -8 5 10 10 5 -8 -25  -40 -25 -15 -10 -10 -15 -25 -40"""),
}


def evaluate(board: str) -> int:
    """Material and placement in centipawns, from White's point of view."""
    heavy = sum(VALUE[p.upper()] for p in board if p in "QRBNqrbn")
    king = "E" if heavy <= 1700 else "K"                       # the endgame king walks out
    score = 0
    for s, p in enumerate(board):
        if p == ".":
            continue
        kind = p.upper()
        table = BONUS[king if kind == "K" else kind]
        if p.isupper():
            score += VALUE[kind] + table[s]
        else:
            score -= VALUE[kind] + table[(7 - s // 8) * 8 + s % 8]
    return score


MATE = 100_000
MORPHY = 6                               # level 6: the engine that learned from Paul Morphy
LEVELS = {1: (1, 0.4, 120), 2: (2, 1.0, 40), 3: (3, 2.0, 12), 4: (4, 4.0, 0), 5: (6, 8.0, 0)}  # depth, s, noise


class _Timeout(Exception):
    pass


def material_judge(pos: Unit) -> int:
    """The default evaluation, for the side to move."""
    return (1 if pos[SIDE_CELL] else -1) * evaluate(pos.text[:64])


class Search:
    def __init__(self, deadline: float, judge=material_judge):
        self.deadline, self.nodes, self.judge = deadline, 0, judge

    def _ordered(self, pos: Unit, moves: list) -> list:
        board = pos.text
        return sorted(moves, key=lambda m: -(VALUE.get(board[m[1]].upper(), 0) * 10 - VALUE[board[m[0]].upper()] // 10
                                             + (800 if m[2] == "Q" else 0)) if board[m[1]] != "." or m[2] else 0)

    def _children(self, pos: Unit, captures_only: bool = False):
        board, white, castling, ep, _, _ = parse(pos)
        moves = pseudo_moves(board, white, castling, ep)
        if captures_only:
            moves = [m for m in moves if board[m[1]] != "." or m[2] == "Q"]
        for m in self._ordered(pos, moves):
            child = play(pos, m)
            if not in_check(child.text[:64], white):
                yield m, child

    def quiesce(self, pos: Unit, alpha: int, beta: int, depth: int = 0) -> int:
        self.nodes += 1
        stand = self.judge(pos)
        if stand >= beta or depth >= 6:
            return stand
        alpha = max(alpha, stand)
        for _, child in self._children(pos, captures_only=True):
            score = -self.quiesce(child, -beta, -alpha, depth + 1)
            if score >= beta:
                return score
            alpha = max(alpha, score)
        return alpha

    def negamax(self, pos: Unit, depth: int, alpha: int, beta: int, ply: int) -> int:
        self.nodes += 1
        if self.nodes % 512 == 0 and time.monotonic() > self.deadline:
            raise _Timeout
        if depth == 0:
            return self.quiesce(pos, alpha, beta)
        best, any_move = -MATE, False
        for _, child in self._children(pos):
            any_move = True
            score = -self.negamax(child, depth - 1, -beta, -alpha, ply + 1)
            if score > best:
                best = score
            alpha = max(alpha, score)
            if alpha >= beta:
                break
        if not any_move:
            board, white, *_ = parse(pos)
            return -MATE + ply if in_check(board, white) else 0
        return best


def ranked_moves(pos: Unit, level: int, history: tuple = (), judge=material_judge, limits=None) -> list:
    """[(score, move), ...] best first, from the deepest search that finished in time.
    Iterative deepening; judge: the evaluation for the side to move; limits: (depth, seconds,
    noise) instead of the level's. Scores are centipawns for the side to move."""
    max_depth, seconds, noise = limits or LEVELS[level]
    search = Search(time.monotonic() + seconds, judge)
    legal = legal_moves(pos)
    if not legal:
        return []
    seen = {key(h) for h in history}
    ranked, order = [(0, m) for m in legal], legal
    for depth in range(1, max_depth + 1):
        try:
            scored = []
            for m in order:
                child = play(pos, m)
                score = -search.negamax(child, depth - 1, -MATE, MATE, 1)
                if key(child) in seen:                          # avoid repeating when ahead
                    score -= 25
                if abs(score) < MATE - 100:                     # noise never hides a mate
                    score += random.uniform(-noise, noise)
                scored.append((score, m))
            scored.sort(key=lambda x: -x[0])
            ranked, order = scored, [m for _, m in scored]
            if abs(scored[0][0]) > MATE - 100:
                break
        except _Timeout:
            break
    return ranked


def best_move(pos: Unit, level: int, history: tuple = (), judge=material_judge, limits=None):
    """The computer's move at a level 1-5 (see ranked_moves)."""
    ranked = ranked_moves(pos, level, history, judge, limits)
    return ranked[0][1] if ranked else None


def score_text(score: float) -> str:
    if abs(score) > MATE - 100:
        moves = int(MATE - abs(score) + 1) // 2
        return f"mate in {moves}" if score > 0 else f"mated in {moves}"
    return f"{score / 100:+.2f}"


ADVISERS = ("engine", "Morphy")
ADVICE = 3                                    # how many moves the adviser recommends
ADVICE_LIMITS = (4, 3.0, 0)                   # the engine adviser: depth 4, three seconds
if WEB:   # a browser has no threads: the search runs between frames, so it is kept short
    LEVELS = {k: (depth, min(seconds, 2.0), noise) for k, (depth, seconds, noise) in LEVELS.items()}
    ADVICE_LIMITS = (4, 1.5, 0)


_POOL = None


def _pool():
    """Two worker processes for the engines (made the first time they are needed): thinking in
    them leaves this process to draw, where a thread would compete with the drawing for the
    interpreter. Two, so a search left over from a finished game holds nothing up."""
    global _POOL
    if _POOL is None:
        import atexit
        import concurrent.futures
        import multiprocessing
        # fork on Linux (nothing to re-import; the workers only compute, never touch the window),
        # spawn elsewhere
        method = "fork" if sys.platform == "linux" else "spawn"
        _POOL = concurrent.futures.ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context(method))
        atexit.register(_stop_pool)
    return _POOL


def _stop_pool():
    """At exit: stop the workers at once (a search still running is of no use now)."""
    if _POOL is not None:
        for process in list(getattr(_POOL, "_processes", {}).values()):
            process.terminate()
        _POOL.shutdown(wait=False, cancel_futures=True)


class _Job:
    """Work done elsewhere: in a worker process, in a thread if processes cannot be had, or at
    once in a browser (which has neither)."""

    def __init__(self, fn, *args):
        self.future, self.result, self.finished = None, None, False
        if WEB:
            self.result, self.finished = fn(*args), True
            return
        try:
            self.future = _pool().submit(fn, *args)
        except Exception:                                  # no processes here: a thread will do
            threading.Thread(target=self._run, args=(fn, *args), daemon=True).start()

    def _run(self, fn, *args):
        self.result, self.finished = fn(*args), True

    def done(self) -> bool:
        if self.future is not None and not self.finished and self.future.done():
            try:
                self.result = self.future.result()
            except Exception:                              # a worker lost: think here instead
                self.future = None
                threading.Thread(target=self._run, args=self._retry, daemon=True).start()
                return False
            self.finished = True
        return self.finished


def _think(pos: Unit, level: int, history: tuple):
    if level == MORPHY:
        import unit_morphy  # the Morphy-style engine
        return unit_morphy.engine().best_move(pos, history)
    return best_move(pos, level, history)


def _advise(pos: Unit, history: tuple, who: str) -> list:
    if who == "Morphy":
        import unit_morphy
        return unit_morphy.engine().recommend(pos, history, ADVICE)
    ranked = ranked_moves(pos, 4, history, limits=ADVICE_LIMITS)
    return [(m, score_text(score)) for score, m in ranked[:ADVICE]]


ALLOWANCE = {"engine": 5, "Morphy": 5}        # limited advice: asks per player, game and adviser


class Adviser:
    """Recommends the best ADVICE moves for the side to move, in a worker: [(move, note)]."""

    def __init__(self, pos: Unit, history: tuple, who: str):
        self.pos, self.who = pos, who
        self._job = _Job(_advise, pos, history, who)
        self._job._retry = (_advise, pos, history, who)

    @property
    def done(self) -> bool:
        return self._job.done()

    @property
    def options(self) -> list:
        return self._job.result if self._job.done() else []


class Thinker:
    """Runs best_move in a worker so the board keeps drawing; the result names its position."""

    def __init__(self, pos: Unit, level: int, history: tuple):
        self.pos = pos
        self._job = _Job(_think, pos, level, history)
        self._job._retry = (_think, pos, level, history)

    @property
    def done(self) -> bool:
        return self._job.done()

    @property
    def move(self):
        return self._job.result if self._job.done() else None


# ---------------------------------------------------------------------------
# Master games (PGN files from scripts/download_chess.py)
# ---------------------------------------------------------------------------

GAMES = Path(__file__).resolve().parent.parent / "library" / "chess" / "games"
_TAG = re.compile(r'\[(\w+)\s+"([^"]*)"\]')


def read_pgn(text: str) -> list:
    """[(headers, [san, ...]), ...] from PGN text; comments, variations and NAGs dropped."""
    games = []
    for chunk in re.split(r"\n(?=\[Event )", text):
        headers = dict(_TAG.findall(chunk))
        body = _TAG.sub("", chunk)
        body = re.sub(r"\{[^}]*\}|;[^\n]*", " ", body)
        while "(" in body:
            body = re.sub(r"\([^()]*\)", " ", body)
        body = re.sub(r"\$\d+|\d+\.(\.\.)?|1-0|0-1|1/2-1/2|1/2|½-½|½|\*|\x1a", " ", body)
        moves = body.split()
        if headers and moves:
            games.append((headers, moves))
    return games


def random_master_game(rng=random):
    files = sorted(GAMES.glob("*.pgn")) if GAMES.exists() else []
    if not files:
        return None
    path = rng.choice(files)
    games = read_pgn(path.read_text(encoding="utf-8", errors="replace"))
    good = [g for g in games if 30 <= len(g[1]) <= 160]
    return rng.choice(good or games) if games else None


# ---------------------------------------------------------------------------
# The interface
# ---------------------------------------------------------------------------

TITLE, PLAYING, OVER, PROMOTE, REPLAY = range(5)
MODES = {1: "you (White) vs computer", 2: "computer vs you (Black)", 3: "two players", 4: "computer vs computer"}
NONE = 64
CLICK = 1000                                 # key codes 1000-1063: a square clicked with the mouse

UI = Layout(
    screen="int", mode="int", level=("count", 2), show="bool", flipped="bool",   # level 6: Morphy
    cursor=("count", 3), selected=("count", 3), last_from=("count", 3), last_to=("count", 3),
    promo_from=("count", 3), promo_to=("count", 3), counted="bool", replay_at=("count", 3),
    advice="bool", adviser="int",               # recommendations on; 0 the engine, 1 Morphy
    limited="bool",                             # advice rationed by ALLOWANCE; the asks left:
    white_engine=("count", 2), white_morphy=("count", 2), black_engine=("count", 2), black_morphy=("count", 2),
)
get, put = UI.get, UI.set


def left_field(white: bool, who: str) -> str:
    """The UI field counting the asks `who` has left for one side."""
    return ("white_" if white else "black_") + who.lower()


class Game:
    """The Units of one game: interface state, positions so far, moves in SAN, the computer."""

    __slots__ = ("ui", "history", "moves", "records", "thinker", "result", "replay", "advice")

    def __init__(self, ui, history, moves, records, thinker=None, result=None, replay=None, advice=None):
        self.ui, self.history, self.moves, self.records = ui, history, moves, records
        self.thinker, self.result, self.replay, self.advice = thinker, result, replay, advice

    @property
    def pos(self) -> Unit:
        return self.history[-1]

    def but(self, **changes) -> Game:
        values = {name: getattr(self, name) for name in self.__slots__}
        values.update(changes)
        return Game(**values)


def new_game(records, mode=4, level=3, screen=TITLE, show=False, advice=False, adviser=0,
             limited=False) -> Game:
    allowance = {left_field(white, who): n for white in (True, False) for who, n in ALLOWANCE.items()}
    ui = UI.new(screen=screen, mode=mode, level=level, show=show, flipped=mode == 2,
                cursor=12 if mode != 2 else 52, selected=NONE, last_from=NONE, last_to=NONE,
                advice=advice and not limited, adviser=adviser, limited=limited, **allowance)
    return Game(ui, (from_fen(START),), (), records)


def computer_to_move(g: Game) -> bool:
    mode, white = get(g.ui, "mode"), g.pos[SIDE_CELL]
    return mode == 4 or (mode == 1 and not white) or (mode == 2 and white)


def apply(g: Game, move: tuple) -> Game:
    text = san(g.pos, move)
    after = play(g.pos, move)
    g = g.but(history=g.history + (after,), moves=g.moves + (text,), thinker=None, advice=None,
              ui=put(g.ui, last_from=move[0], last_to=move[1], selected=NONE,
                     advice=get(g.ui, "advice") and not get(g.ui, "limited")))
    result = outcome(after, g.history)
    if result:
        g = g.but(result=result, ui=put(g.ui, screen=OVER if get(g.ui, "screen") != TITLE else TITLE))
    return g


def sounds(before: Game, after: Game) -> list:
    """The sounds one frame calls for (see unitsound.py): a move, a capture, castling, check, the
    end of the game. Silent behind the title screen and when moves are taken back."""
    if TITLE in (get(before.ui, "screen"), get(after.ui, "screen")):
        return []
    n = len(before.moves)
    if len(after.moves) != n + 1 or after.moves[:n] != before.moves:
        return []
    move = after.moves[-1]
    out = ["castle" if move.startswith("O-O") else "capture" if "x" in move else "move"]
    if after.result and not before.result:
        out.append("end")
    elif "+" in move:
        out.append("check")
    return out


def finish(g: Game) -> Game:
    """Count a win against the computer once, in the records Unit."""
    if get(g.ui, "counted") or not g.result or get(g.ui, "mode") not in (1, 2):
        return g
    won = (g.result[0] == "1-0" and get(g.ui, "mode") == 1) or (g.result[0] == "0-1" and get(g.ui, "mode") == 2)
    records = g.records
    if won:
        level = get(g.ui, "level")
        records = RECORDS.set(records, chess_wins=RECORDS.get(records, "chess_wins") + 1,
                              chess_beaten=max(RECORDS.get(records, "chess_beaten"), min(level, 5)))
        if level == MORPHY:
            records = RECORDS.set(records, morphy_beaten=True)
        save_records(records)
    return g.but(records=records, ui=put(g.ui, counted=True))


def square_of_key(keys: set):
    for k in keys:
        if CLICK <= k < CLICK + 64:
            return k - CLICK
    return None


def choose(g: Game, square: int) -> Game:
    """Select a piece, or move the selected piece to `square`."""
    board, white, *_ = parse(g.pos)
    selected = get(g.ui, "selected")
    piece = board[square]
    if piece != "." and piece.isupper() == white:
        return g.but(ui=put(g.ui, selected=square, cursor=square))
    if selected == NONE:
        return g
    options = [m for m in legal_moves(g.pos) if m[0] == selected and m[1] == square]
    if not options:
        return g.but(ui=put(g.ui, selected=NONE))
    if options[0][2]:                                           # a pawn reaches the last rank
        return g.but(ui=put(g.ui, screen=PROMOTE, promo_from=selected, promo_to=square))
    return apply(g, options[0])


def start_replay(g: Game) -> Game:
    game = random_master_game()
    if not game:
        return g
    headers, sans = game
    pos, history, moves = from_fen(headers.get("FEN", START)), [], []
    history.append(pos)
    for text in sans:
        move = parse_san(pos, text)
        if move is None:
            break
        moves.append(san(pos, move))
        pos = play(pos, move)
        history.append(pos)
    ui = put(g.ui, screen=REPLAY, replay_at=0, selected=NONE, last_from=NONE, last_to=NONE, flipped=False)
    return g.but(ui=ui, replay=(headers, tuple(history), tuple(moves)), result=None, thinker=None)


def tick(g: Game, keys: set):
    screen = get(g.ui, "screen")
    if pressed(keys, "q", 27):
        if screen == TITLE:
            return None
        return new_game(g.records, 4, get(g.ui, "level"), TITLE, get(g.ui, "show"),
                        limited=get(g.ui, "limited"))
    if pressed(keys, "u"):
        g = g.but(ui=put(g.ui, show=not get(g.ui, "show")))
    if pressed(keys, "f"):
        g = g.but(ui=put(g.ui, flipped=not get(g.ui, "flipped")))
    if screen == TITLE:
        level = get(g.ui, "level")
        if pressed(keys, 260, "-"):
            g = g.but(ui=put(g.ui, level=max(1, level - 1)))
        if pressed(keys, 261, "+", "="):
            g = g.but(ui=put(g.ui, level=min(MORPHY, level + 1)))
        for mode in (1, 2, 3, 4):
            if pressed(keys, str(mode)):
                return new_game(g.records, mode, get(g.ui, "level"), PLAYING, get(g.ui, "show"),
                                get(g.ui, "advice"), get(g.ui, "adviser"), get(g.ui, "limited"))
        if pressed(keys, "l"):
            g = g.but(ui=put(g.ui, limited=not get(g.ui, "limited")))
        if pressed(keys, "5", "r"):
            return start_replay(g)
        return think(g, background=True)
    if screen == REPLAY:
        headers, history, moves = g.replay
        at = get(g.ui, "replay_at")
        if pressed(keys, 261, " ", 10, 13):
            at = min(len(moves), at + 1)
        if pressed(keys, 260, 263, 127):
            at = max(0, at - 1)
        if pressed(keys, 262):                                   # Home
            at = 0
        if pressed(keys, "n"):
            return start_replay(g)
        return g.but(ui=put(g.ui, replay_at=at))
    if screen == OVER:
        g = finish(g)
        if pressed(keys, " ", 10, 13):
            return new_game(g.records, get(g.ui, "mode"), get(g.ui, "level"), PLAYING, get(g.ui, "show"),
                            get(g.ui, "advice"), get(g.ui, "adviser"), get(g.ui, "limited"))
        if pressed(keys, "t"):
            return takeback(g)
        return g
    if screen == PROMOTE:
        for letter in "qrbn":
            if pressed(keys, letter):
                move = (get(g.ui, "promo_from"), get(g.ui, "promo_to"), letter.upper())
                return apply(g.but(ui=put(g.ui, screen=PLAYING)), move)
        if pressed(keys, "x", 263):
            return g.but(ui=put(g.ui, screen=PLAYING, selected=NONE))
        return g
    if pressed(keys, "t"):
        return takeback(g)
    if computer_to_move(g):
        return think(g)
    g = advise(g, keys)
    if g.advice and g.advice.done:                               # 1-3: play a recommendation
        for n, (move, _) in enumerate(g.advice.options, 1):
            if pressed(keys, str(n)):
                return apply(g, move)
    cursor = get(g.ui, "cursor")
    up = -1 if get(g.ui, "flipped") else 1
    moves = {259: 8 * up, 258: -8 * up, 261: up, 260: -up}      # KEY_UP, DOWN, RIGHT, LEFT
    for code, step in moves.items():
        if code in keys:
            target = cursor + step
            if 0 <= target < 64 and (abs(step) == 8 or target // 8 == cursor // 8):
                cursor = target
    g = g.but(ui=put(g.ui, cursor=cursor))
    if pressed(keys, "x", 263):
        g = g.but(ui=put(g.ui, selected=NONE))
    clicked = square_of_key(keys)
    if clicked is not None:
        g = g.but(ui=put(g.ui, cursor=clicked))
        return choose(g, clicked)
    if pressed(keys, " ", 10, 13):
        return choose(g, cursor)
    return g


def morphy_available() -> bool:
    import unit_morphy
    return unit_morphy.MODEL.exists()


def asks_left(g: Game) -> int:
    """How many more times the side to move may ask the chosen adviser in a limited game."""
    return get(g.ui, left_field(g.pos[SIDE_CELL], ADVISERS[get(g.ui, "adviser")]))


def advise(g: Game, keys: set) -> Game:
    """H turns recommendations on and off, A switches the adviser; on your turn the adviser
    works on the position in the background. In a limited game H asks for this move only and
    uses up one of the side's asks of that adviser; A puts away advice already given."""
    limited = get(g.ui, "limited")
    if pressed(keys, "a"):
        adviser = (get(g.ui, "adviser") + 1) % len(ADVISERS)
        if ADVISERS[adviser] == "Morphy" and not morphy_available():
            adviser = 0
        g = g.but(ui=put(g.ui, adviser=adviser, advice=get(g.ui, "advice") and not limited), advice=None)
    if pressed(keys, "h"):
        if get(g.ui, "advice") or not limited:
            g = g.but(ui=put(g.ui, advice=not get(g.ui, "advice")), advice=None)
        elif asks_left(g) > 0:
            field = left_field(g.pos[SIDE_CELL], ADVISERS[get(g.ui, "adviser")])
            g = g.but(ui=put(g.ui, advice=True, **{field: asks_left(g) - 1}), advice=None)
    if not get(g.ui, "advice"):
        return g.but(advice=None) if g.advice else g
    if g.advice is None or g.advice.pos is not g.pos:
        return g.but(advice=Adviser(g.pos, g.history, ADVISERS[get(g.ui, "adviser")]))
    return g


def think(g: Game, background: bool = False) -> Game:
    """Start the computer on the current position, or play its move once it is found."""
    if g.result:
        if background:                                            # the menu's game starts over
            return new_game(g.records, 4, get(g.ui, "level"), TITLE, get(g.ui, "show"),
                            limited=get(g.ui, "limited"))
        return g
    if g.thinker is None or g.thinker.pos is not g.pos:
        level = get(g.ui, "level") if not background else 2
        return g.but(thinker=Thinker(g.pos, level, g.history))
    if g.thinker.done and g.thinker.move:
        return apply(g, g.thinker.move)
    return g


def takeback(g: Game) -> Game:
    """Undo the last move, or the last two against the computer, so it is your move again."""
    steps = 2 if get(g.ui, "mode") in (1, 2) else 1
    steps = min(steps, len(g.history) - 1)
    if steps <= 0:
        return g
    history, moves = g.history[:-steps], g.moves[:-steps]
    if get(g.ui, "mode") in (1, 2) and len(history) > 1 and computer_to_move(g.but(history=history)):
        history, moves = history[:-1], moves[:-1]                # still the computer's turn: one more
    return g.but(history=history, moves=moves, result=None, thinker=None, advice=None,
                 ui=put(g.ui, screen=PLAYING, selected=NONE, last_from=NONE, last_to=NONE, counted=False,
                        advice=get(g.ui, "advice") and not get(g.ui, "limited")))


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

def board_marks(g: Game, pos: Unit, last=None) -> dict:
    marks = {}
    board, white, *_ = parse(pos)
    if last and last[0] != NONE:
        marks[last[0]] = marks[last[1]] = "last"
    if in_check(board, white):
        marks[board.find("K" if white else "k")] = "check"
    screen = get(g.ui, "screen")
    if screen in (PLAYING, PROMOTE):
        selected = get(g.ui, "selected")
        if selected != NONE:
            marks[selected] = "selected"
            for m in legal_moves(pos):
                if m[0] == selected:
                    marks[m[1]] = "capture" if board[m[1]] != "." else "target"
        if not computer_to_move(g):
            marks["cursor"] = get(g.ui, "cursor")               # drawn as a frame over any mark
            if g.advice and g.advice.done and g.advice.pos is pos:
                marks["hints"] = [(m[0], m[1], n) for n, (m, _) in enumerate(g.advice.options, 1)]
    return marks


def move_lines(moves: tuple, rows: int) -> list:
    pairs = [f"{i // 2 + 1:>3}. {moves[i]:<8}{moves[i + 1] if i + 1 < len(moves) else ''}"
             for i in range(0, len(moves), 2)]
    return pairs[-rows:]


def shown(g: Game) -> tuple:
    """(the position on the board, the moves listed, the last move as (from, to)): the game's,
    or the replayed game's at the move being looked at."""
    if get(g.ui, "screen") != REPLAY:
        return g.pos, g.moves, (get(g.ui, "last_from"), get(g.ui, "last_to"))
    headers, history, moves = g.replay
    at = get(g.ui, "replay_at")
    pos, last = history[at], None
    if at:
        prev, now = history[at - 1].text[:64], pos.text[:64]
        changed = [s for s in range(64) if prev[s] != now[s]]
        frm = [s for s in changed if now[s] == "."]
        to = [s for s in changed if now[s] != "."]
        last = (frm[0] if frm else NONE, to[0] if to else NONE)
    return pos, moves[:at], last


def panel_rows(g: Game) -> list:
    """The panel beside the board, as (row, text, colour, bold), for either screen."""
    screen = get(g.ui, "screen")
    pos, moves, _ = shown(g)
    board, white, *_ = parse(pos)
    rows = [(0, "U N I T   C H E S S", "yellow", True)]
    mode = get(g.ui, "mode")
    level = get(g.ui, "level")
    dots = "Paul Morphy" if level == MORPHY else "●" * level + "○" * (5 - level)
    if screen == REPLAY:
        headers, _, all_moves = g.replay
        at = get(g.ui, "replay_at")
        rows += [(2, f"{headers.get('White', '?')[:26]}", None, True),
                 (3, f"{headers.get('Black', '?')[:26]}", None, False),
                 (4, f"{headers.get('Event', '')[:20]} {headers.get('Date', '')[:4]}", "cyan", False),
                 (5, f"move {at} of {len(all_moves)}  {headers.get('Result', '')}", "yellow", False)]
    else:
        rows += [(2, MODES[mode], None, True), (3, f"computer {dots}" if mode != 3 else "", "cyan", False)]
        if g.result:
            status, colour = f"{g.result[0]} · {g.result[1]}", "green"
        elif g.thinker and not g.thinker.done and screen != TITLE:
            status, colour = "the computer is thinking…", "magenta"
        else:
            status = ("White" if white else "Black") + " to move" + (" · CHECK" if in_check(board, white) else "")
            colour = "red" if in_check(board, white) else None
        rows.append((5, status, colour, True))
    advising = screen == PLAYING and get(g.ui, "advice") and not computer_to_move(g) and not g.result
    if get(g.ui, "show"):
        rows += [(7 + i, line, "cyan" if i == 0 else None, False) for i, line in enumerate(position_lines(pos))]
    else:
        rows += [(7 + i, line, None, False) for i, line in enumerate(move_lines(moves, 8 if advising else 15))]
    if advising:
        who = ADVISERS[get(g.ui, "adviser")]
        rows.append((16, f"advice · {who}", "green", True))
        if g.advice is None or not g.advice.done:
            rows.append((17, "thinking…", "magenta", False))
        else:
            for n, (move, note) in enumerate(g.advice.options, 1):
                rows.append((16 + n, f"{n} {san(pos, move):<7} {note}"[:28], ("green", "cyan", None)[n - 1], False))
        rows.append((21, "1-3 play · H hide · A adviser", "blue", False))
    elif screen == PLAYING and not g.result and mode != 4 and not computer_to_move(g):
        if not get(g.ui, "limited"):
            rows.append((21, "H: recommend moves", "blue", False))
        elif asks_left(g):
            rows.append((21, f"H: ask {ADVISERS[get(g.ui, 'adviser')]} ({asks_left(g)} left) · A", "blue", False))
        else:
            rows.append((21, f"no {ADVISERS[get(g.ui, 'adviser')]} advice left · A", "red", False))
    if screen == PLAYING and get(g.ui, "limited") and mode != 4 and not computer_to_move(g) and not g.result:
        left = " · ".join(f"{who} {get(g.ui, left_field(white, who))}" for who in ADVISERS)
        rows.append((20, f"asks left: {left}", "cyan", False))
    rows.append((23, "←/→ step · N next game · Q menu" if screen == REPLAY else "X · T back · F flip · U · Q",
                 "blue", False))
    return rows


def dialog(g: Game):
    """The dialog over the board, if any: (top row, title, lines, colour, width)."""
    screen = get(g.ui, "screen")
    level = get(g.ui, "level")
    dots = "Paul Morphy" if level == MORPHY else "●" * level + "○" * (5 - level)
    if screen == TITLE:
        beaten = RECORDS.get(g.records, "chess_beaten")
        wins = RECORDS.get(g.records, "chess_wins")
        record = f"wins {wins} · beaten {'●' * beaten + '○' * (5 - beaten)}" if wins else "computer not beaten yet"
        if RECORDS.get(g.records, "morphy_beaten"):
            record += " · Morphy!"
        allowance = " + ".join(f"{n} {who}" for who, n in ALLOWANCE.items())
        rationed = f"L     advice: {allowance if get(g.ui, 'limited') else 'unlimited'}"
        return (5, "U N I T   C H E S S", ["1     play White", "2     play Black", "3     two players",
                                           "4     watch the computer", "5     replay a master game", "",
                                           f"← →   {dots}", rationed, "Q     quit", "", record], "yellow", 34)
    if screen == PROMOTE:
        return 9, "PROMOTE TO", ["Q queen   R rook", "B bishop  N knight", "", "X     cancel"], "yellow", 32
    if screen == OVER:
        mode = get(g.ui, "mode")
        result, reason = g.result
        if mode in (1, 2):
            won = (result == "1-0") == (mode == 1) and result != "½-½"
            title = "YOU WIN!" if won else "DRAW" if result == "½-½" else "THE COMPUTER WINS"
        else:
            title = {"1-0": "WHITE WINS", "0-1": "BLACK WINS"}.get(result, "DRAW")
        return (8, title, [f"{result} · {reason}", f"{(len(g.moves) + 1) // 2} moves", "", "space play again",
                           "T     take back", "Q     menu"], "green", 32)
    return None


def draw(scr, g: Game):
    pos, _, last = shown(g)
    board, *_ = parse(pos)
    scr.board(0, 0, board, board_marks(g, pos, last), get(g.ui, "flipped"))
    for row, text, colour, bold in panel_rows(g):
        scr.put(row, 52, text, colour, bold)
    box = dialog(g)
    if box:
        top, title, items, colour, width = box
        scr.dialog(top, title, items, colour, width=width)


def position_lines(pos: Unit) -> list:
    """The position Unit, cell by cell: the board, then the typed cells."""
    board, white, castling, ep, half, full = parse(pos)
    lines = [f"position Unit · {len(pos)}/125 cells"]
    for rank in range(7, -1, -1):
        lines.append(f" {rank * 8:>2}-{rank * 8 + 7:<2} {board[rank * 8:rank * 8 + 8]}")
    lines.append(f" 64 side   {'T' if white else 'F'}  (white to move)")
    lines.append(" 65 castle " + " ".join("T" if c in castling else "F" for c in "KQkq"))
    lines.append(f" 69 e.p.   {_number(pos.cells, EP_CELL, 2)}  half {half}")
    lines.append(f" 74 move   {full}")
    lines.append(f" digest {pos.digest()[:16]}")
    return lines



# ---------------------------------------------------------------------------
# The unipixel screen: the board drawn straight onto the grid, with pixel-art pieces
# ---------------------------------------------------------------------------

_SPRITES = {
    "P": ["", "", "", ".....###.....", "....#####....", "....#####....", ".....###.....", "....#####....",
          ".....###.....", ".....###.....", "....#####....", "...#######...", "..#########..", "..#########.."],
    "R": ["", "..##.###.##..", "..#########..", "..#########..", "...#######...", "....#####....", "....#####....",
          "....#####....", "....#####....", "....#####....", "...#######...", "..#########..", ".###########.",
          ".###########."],
    "N": [".....##.#....", "....######...", "...########..", "..###.######.", ".##########..", ".####..####..",
          ".....#####...", "....######...", "....######...", "...#######...", "...#######...", "..#########..",
          ".###########.", ".###########."],
    "B": ["......#......", ".....###.....", "....##.##....", "....#.###....", "....#####....", ".....###.....",
          "....#####....", ".....###.....", ".....###.....", "....#####....", "...#######...", "..#########..",
          ".###########.", ".###########."],
    "Q": [".#...#.#...#.", ".##..###..##.", ".###.###.###.", "..#########..", "..#########..", "...#######...",
          "....#####....", "....#####....", "....#####....", "...#######...", "...#######...", "..#########..",
          ".###########.", ".###########."],
    "K": ["......#......", ".....###.....", "......#......", "...#.###.#...", "..#########..", "..#########..",
          "...#######...", "....#####....", "....#####....", "....#####....", "...#######...", "..#########..",
          ".###########.", ".###########."],
}
SPRITES = {k: np.array([[c == "#" for c in (row or "." * 13)] for row in rows], bool) for k, rows in _SPRITES.items()}
PIECE_RGB = {True: ((246, 240, 224), (196, 184, 162), (20, 18, 22)),     # white: body, shade, outline
             False: ((50, 46, 56), (92, 88, 100), (226, 218, 198))}      # black
LIGHT_SQ, DARK_SQ = (255, 204, 153), (153, 102, 51)       # exact palette colours: no dither
MARK_RGB = {"last": (236, 214, 90), "selected": (120, 196, 110), "check": (230, 70, 60)}
ARROW_RGB = {1: (40, 180, 90), 2: (60, 130, 220), 3: (160, 160, 160)}
COLOURS = {None: TEXT, "yellow": YELLOW, "green": GREEN, "red": RED, "blue": BLUE, "cyan": CYAN,
           "magenta": MAGENTA, "white": WHITE}


def _piece_mask(piece: str, square: int) -> np.ndarray:
    """A piece's sprite fitted to a square (nearest neighbour), centred, sitting near its foot."""
    sprite = SPRITES[piece.upper()]
    h, w = sprite.shape
    k = min(1.0, (square - 3) / h)
    if k < 1:
        rows = (np.arange(int(h * k)) / k).astype(int)
        cols = (np.arange(int(w * k)) / k).astype(int)
        sprite = sprite[rows][:, cols]
    out = np.zeros((square, square), bool)
    h, w = sprite.shape
    y, x = max(0, square - h - 2), (square - w) // 2
    out[y:y + h, x:x + w] = sprite[:square - y, :square - x]
    return out


def pixels(fr, g: Game):
    """The game on the unipixel grid: a wooden board with pixel-art pieces, the panel beside it.
    The board's place is left on the frame (fr.board), so the arcade can map clicks onto it."""
    pos, _, last = shown(g)
    board, *_ = parse(pos)
    marks = board_marks(g, pos, last)
    flipped = get(g.ui, "flipped")
    m = max(3, fr.rows // 40)
    square = max(8, min((fr.rows - 2 * m) // 8, int(fr.cols * 0.56) // 8))
    side = 8 * square
    x0, y0 = m + 1, (fr.rows - side) // 2
    fr.board = (x0, y0, square, flipped)
    fr.rect(x0 - 3, y0 - 3, x0 + side + 3, y0 + side + 3, (78, 52, 34))       # the board's frame
    fr.frame(x0 - 3, y0 - 3, x0 + side + 3, y0 + side + 3, (40, 26, 18))
    cursor = marks.get("cursor")
    whites, blacks = fr.layer(), fr.layer()

    def place(sq):
        rank, f = sq // 8, sq % 8
        col, row = (7 - f, rank) if flipped else (f, 7 - rank)
        return x0 + col * square, y0 + row * square

    for sq in range(64):
        rank, f = sq // 8, sq % 8
        x, y = place(sq)
        light = (rank + f) % 2 == 1
        base = LIGHT_SQ if light else DARK_SQ
        fr.rect(x, y, x + square, y + square, base)
        mark = marks.get(sq)
        if mark in MARK_RGB:
            fr.rect(x, y, x + square, y + square, MARK_RGB[mark], 0.6)
        ink = (102, 51, 0) if light else LIGHT_SQ
        col, row = (x - x0) // square, (y - y0) // square
        if col == 0:
            fr.text(x + 1, y + 1, str(rank + 1), ink)
        if row == 7:
            fr.text(x + square - 4, y + square - 6, "ABCDEFGH"[f], ink)
        piece = board[sq]
        if piece != ".":
            white = piece.isupper()
            body, shade, _ = PIECE_RGB[white]
            mask = _piece_mask(piece, square)
            layer = whites if white else blacks
            layer.mask(x, y, mask, body)
            right = mask.copy()
            right[:, : square // 2 + 1] = False
            layer.mask(x, y, right, shade)
        if mark == "target":
            fr.disc(x + square / 2, y + square / 2, square * 0.14, (60, 96, 60))
        elif mark == "capture":
            ys, xs = np.mgrid[0:square, 0:square] + 0.5
            d = np.hypot(xs - square / 2, ys - square / 2)
            fr.mask(x, y, (d <= square * 0.48) & (d >= square * 0.38), (60, 96, 60))
    fr.stamp(whites, PIECE_RGB[True][2])
    fr.stamp(blacks, PIECE_RGB[False][2])
    if cursor is not None and cursor != NONE:
        x, y = place(cursor)
        fr.frame(x, y, x + square, y + square, BLUE, 2)
    for frm, to, n in sorted(marks.get("hints", []), key=lambda h: -h[2]):   # recommended moves
        (ax, ay), (bx, by) = place(frm), place(to)
        ax, ay, bx, by = ax + square / 2, ay + square / 2, bx + square / 2, by + square / 2
        length = max(1e-6, math.hypot(bx - ax, by - ay))
        dx, dy = (bx - ax) / length, (by - ay) / length
        tip = (bx - dx * square * 0.18, by - dy * square * 0.18)
        head = square * 0.36
        base = (tip[0] - dx * head, tip[1] - dy * head)
        fr.line(ax, ay, base[0], base[1], ARROW_RGB[n], max(2, square / 7), 0.8)
        fr.poly([tip, (base[0] - dy * head * 0.6, base[1] + dx * head * 0.6),
                 (base[0] + dy * head * 0.6, base[1] - dx * head * 0.6)], ARROW_RGB[n], 0.8)
        fr.disc(ax, ay, square * 0.2, ARROW_RGB[n])
        fr.text(ax - 1, ay - 2, str(n), WHITE)

    x = x0 + side + m + 3
    width = fr.cols - x - 2
    for row, text, colour, _ in panel_rows(g):
        if row == 0:
            fr.text(x, 3, "UNIT CHESS", YELLOW, shadow=SHADOW)
            continue
        y = 6 + row * 7
        if y + 5 <= fr.rows:
            fr.lines(x, y, [(text, COLOURS.get(colour, TEXT))], width)
    box = dialog(g)
    if box:
        _, title, items, colour, _ = box
        fr.dialog(0, fr.cols, fr.rows // 6, title.replace("   ", " ").replace("U N I T C H E S S", "UNIT CHESS"),
                  [" ".join(item.split()) for item in items], COLOURS.get(colour, YELLOW))

# ---------------------------------------------------------------------------

def demo(level: int, moves: int):
    pos, history = from_fen(START), ()
    line = []
    for _ in range(moves):
        result = outcome(pos, history)
        if result:
            break
        move = best_move(pos, level, history)
        line.append(san(pos, move))
        history += (pos,)
        pos = play(pos, move)
    for i in range(0, len(line), 2):
        print(f"{i // 2 + 1}. {' '.join(line[i:i + 2])}", end="  ")
    print(f"\n{to_fen(pos)}\n{outcome(pos, history + (pos,)) or 'unfinished'}")


def cli():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--demo", type=int, nargs="?", const=40, metavar="MOVES",
                   help="the computer plays itself, printed")
    p.add_argument("--level", type=int, default=2, choices=range(1, 6))
    args = p.parse_args()
    if args.demo:
        demo(args.level, args.demo)
    else:
        run(new_game(load_records()), tick, draw, 20)


if __name__ == "__main__":
    cli()
