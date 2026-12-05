"""A chess engine that plays like Paul Morphy, learned from his games.

    python examples/unit_morphy.py build       # collect his games, build the book, learn the style
    python examples/unit_morphy.py play FEN    # the engine's move in a position
    python examples/unit_chess.py              # menu: ← → to "Paul Morphy" (level 6)

1. **All his games.** Tim Krabbé's "The Full Morphy" (415 games, 156 of them at odds) and
   PGN Mentor's collections, merged and de-duplicated, are written as one standard PGN file,
   library/chess/morphy/all_morphy.pgn.
2. **His openings.** Every position from the first 24 plies of his games where Morphy was to
   move, with the moves he chose (wins count double, losses half). The book is a Unit of
   125-cell records, one depth-3 branch (a 5 x 5 x 5 block of the viewer's cube) each: the
   position Unit's 71 key cells, the move (5 characters), four base-5 digit cells for its
   weight, empty cells to the end of the branch.
3. **His judgement.** For every position where Morphy was to move, each legal move is
   described by what it leads to: material once the captures settle, development, pressure
   on the enemy king, mobility, open lines, pawns, checks, king shelter, the centre. A softmax
   model learns weights that make Morphy's actual moves most likely (behaviour cloning),
   checked on games it did not learn from. The weights become the engine's evaluation.

The book and the weights are saved together in library/chess/morphy/morphy.unit: the
records as the Unit's text, the weights and statistics in its header.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import unit_chess as chess

from unikoodi import Unit, UnitWriter
from unikoodi.cells import decode_v1 as decode
from unikoodi.cells import encode_v1 as encode

LIBRARY = Path(__file__).resolve().parent.parent / "library" / "chess"
MORPHY_DIR = LIBRARY / "morphy"
MODEL = MORPHY_DIR / "morphy.unit"
BOOK_PLIES = 24
RECORD = 125                                     # a book entry: one depth-3 branch, a 5 x 5 x 5 block
EMPTY = encode(None)
FEATURES = ["material", "development", "king attack", "mobility", "open lines", "pawns",
            "check", "king shelter", "centre"]
HOME_MINORS = {True: {1: "N", 6: "N", 2: "B", 5: "B"}, False: {57: "n", 62: "n", 58: "b", 61: "b"}}
CENTRE = (27, 28, 35, 36)                        # d4 e4 d5 e5


# ---------------------------------------------------------------------------
# 1. All of Morphy's games
# ---------------------------------------------------------------------------

def _replay(headers: dict, sans: list):
    """(start position, [moves]) as far as the moves are legal."""
    try:
        pos = chess.from_fen(headers["FEN"]) if "FEN" in headers else chess.from_fen(chess.START)
    except (ValueError, IndexError):
        return None, []
    start, moves = pos, []
    for text in sans:
        move = chess.parse_san(pos, text)
        if move is None:
            break
        moves.append(move)
        pos = chess.play(pos, move)
    return start, moves


def _opponent(headers: dict, white: bool) -> str:
    name = headers.get("Black" if white else "White", "")
    words = re.sub(r"[^a-z ]", " ", name.lower().split(",")[0]).split()
    return words[-1] if words else "?"


def collect() -> list:
    """Every distinct Morphy game: [{"headers", "start", "moves", "white" (Morphy's colour)}].

    The Full Morphy comes first. A game from another collection is the same game when the
    opponent, Morphy's colour and the first 12 plies agree with one already taken (the
    collections transcribe some games differently later on).
    """
    sources = [(MORPHY_DIR / "morphy.pgn", "The Full Morphy"), (MORPHY_DIR / "pmorphy.pgn", "The Full Morphy")]
    sources += [(p, "PGN Mentor") for p in sorted((LIBRARY / "games").glob("*.pgn"))]
    games, seen, openings = [], set(), {}
    for path, source in sources:
        if not path.exists():
            continue
        text = path.read_text(encoding="latin-1" if source == "The Full Morphy" else "utf-8", errors="replace")
        if "Morphy" not in text:
            continue
        for headers, sans in chess.read_pgn(text):
            players = headers.get("White", "") + "|" + headers.get("Black", "")
            if "Morphy" not in players or players.count("Morphy") > 1 and "Alonzo" not in players:
                continue
            start, moves = _replay(headers, sans)
            if len(moves) < 6:
                continue
            fingerprint = (chess.key(start), tuple(moves[:40]))
            if fingerprint in seen:
                continue
            white = "Morphy" in headers.get("White", "") and not headers.get("White", "").startswith("Alonzo")
            opening = (_opponent(headers, white), white, chess.key(start), tuple(moves[:12]))
            if openings.get(opening, source) != source:              # a variant from another collection
                continue
            seen.add(fingerprint)
            openings.setdefault(opening, source)
            games.append({"headers": {**headers, "Source": source}, "start": start, "moves": moves, "white": white})
    return games


def write_pgn(games: list, path: Path) -> None:
    out = []
    for g in games:
        h = g["headers"]
        tags = ["Event", "Site", "Date", "Round", "White", "Black", "Result", "Source"]
        lines = [f'[{t} "{h.get(t, "?")}"]' for t in tags]
        if "FEN" in h:
            lines += ['[SetUp "1"]', f'[FEN "{chess.to_fen(g["start"])}"]']
        pos, words = g["start"], []
        white_first = pos[chess.SIDE_CELL]
        number = chess.parse(pos)[5]
        for i, move in enumerate(g["moves"]):
            if (i == 0 and not white_first):
                words.append(f"{number}...")
            elif pos[chess.SIDE_CELL]:
                words.append(f"{number}.")
            words.append(chess.san(pos, move))
            if not pos[chess.SIDE_CELL]:
                number += 1
            pos = chess.play(pos, move)
        result = h.get("Result", "*")
        words.append("1/2-1/2" if result in ("1/2", "½-½", "1/2-1/2") else result)
        body, line = [], ""
        for w in words:
            if len(line) + len(w) > 78:
                body.append(line.rstrip())
                line = ""
            line += w + " "
        body.append(line.rstrip())
        out.append("\n".join(lines) + "\n\n" + "\n".join(body) + "\n")
    path.write_text("\n".join(out), encoding="utf-8")


def morphy_positions(games: list):
    """(game index, position, Morphy's move, ply) for every move Morphy made."""
    for gi, g in enumerate(games):
        pos = g["start"]
        for ply, move in enumerate(g["moves"]):
            if pos[chess.SIDE_CELL] == g["white"]:
                yield gi, pos, move, ply
            pos = chess.play(pos, move)


def held_out(game: dict) -> bool:
    """A stable fifth of the games, for testing what was learned."""
    h = game["headers"]
    name = f'{h.get("White")}|{h.get("Black")}|{h.get("Date")}|{chess.uci(game["moves"][0])}|{len(game["moves"])}'
    return int(hashlib.md5(name.encode()).hexdigest(), 16) % 5 == 0


# ---------------------------------------------------------------------------
# 2. The opening book: a Unit of 80-cell records
# ---------------------------------------------------------------------------

def _digits(n: int, width: int) -> str:
    out = []
    for _ in range(width):
        n, d = divmod(n, 5)
        out.append(encode(d))
    return "".join(reversed(out))


def build_book(games: list) -> dict:
    """{position key: {uci move: weight}} for Morphy's moves in the first BOOK_PLIES plies."""
    book = defaultdict(lambda: defaultdict(int))
    for gi, pos, move, ply in morphy_positions(games):
        if ply >= BOOK_PLIES:
            continue
        g = games[gi]
        result = g["headers"].get("Result", "")
        won = (result == "1-0") == g["white"] and result in ("1-0", "0-1")
        lost = (result == "0-1") == g["white"] and result in ("1-0", "0-1")
        book[chess.key(pos)][chess.uci(move)] += 4 if won else 1 if lost else 2
    return book


def book_text(book: dict) -> str:
    records = []
    for k, moves in book.items():
        for move, weight in moves.items():
            record = k + move.ljust(5) + _digits(min(weight, 624), 4)
            records.append(record + EMPTY * (RECORD - len(record)))
    return "".join(records)


def read_book(text: str) -> dict:
    book = defaultdict(dict)
    for at in range(0, len(text) - RECORD + 1, RECORD):
        record = text[at:at + RECORD]
        k, move = record[:chess.KEY_CELLS], record[chess.KEY_CELLS:chess.KEY_CELLS + 5].strip()
        weight = 0
        for ch in record[chess.KEY_CELLS + 5:chess.KEY_CELLS + 9]:
            weight = weight * 5 + decode(ch)
        book[k][move] = weight
    return book


# ---------------------------------------------------------------------------
# 3. Features and the learned judgement
# ---------------------------------------------------------------------------

def _zone(s: int) -> list:
    return [s] + chess.KING[s]


def features(pos: Unit, us: bool, material: float | None = None) -> list:
    """What a position offers the side `us` (who has just moved): FEATURES, us minus them."""
    board, to_move, castling, ep, _, _ = chess.parse(pos)
    them = not us
    own, theirs = (str.isupper, str.islower) if us else (str.islower, str.isupper)
    if material is None:
        material = chess.evaluate(board) * (1 if us else -1) / 100
    development = 0
    for side, sign in ((us, 1), (them, -1)):
        development += sign * sum(1 for s, p in HOME_MINORS[side].items() if board[s] != p)
        k = board.find("K" if side else "k")
        if k in ((6, 2) if side else (62, 58)):
            development += sign * 1.5                                    # castled
    attack = 0
    k_them, k_us = board.find("k" if us else "K"), board.find("K" if us else "k")
    if k_them >= 0:
        attack += sum(chess.attacked(board, s, us) for s in _zone(k_them))
    if k_us >= 0:
        attack -= sum(chess.attacked(board, s, them) for s in _zone(k_us))
    mobility = (len(chess.pseudo_moves(board, us, "", -1)) - len(chess.pseudo_moves(board, them, "", -1))) / 10
    lines = 0
    for s, p in enumerate(board):
        if p in "RQrq":
            f = s % 8
            pawns = board[f::8]
            mine = own(p)
            friendly = "P" if p.isupper() else "p"
            if friendly not in pawns:
                lines += 1 if mine else -1
    pawns = board.count("P" if us else "p") - board.count("p" if us else "P")
    check = 1.0 if chess.in_check(board, to_move) and to_move == them else 0.0
    shelter = 0
    for side, sign in ((us, 1), (them, -1)):
        k = board.find("K" if side else "k")
        if k >= 0:
            pawn = "P" if side else "p"
            ahead = 8 if side else -8
            shelter += sign * sum(1 for t in (k + ahead - 1, k + ahead, k + ahead + 1)
                                  if 0 <= t < 64 and abs(t % 8 - k % 8) <= 1 and board[t] == pawn)
    centre = sum((1 if own(board[s]) else -1) for s in CENTRE if board[s] != ".")
    return [material, development, attack, mobility, lines, pawns, check, shelter, centre]


def _settled_material(child: Unit, us: bool) -> float:
    """Material and placement for `us` once the captures in `child` have played out."""
    search = chess.Search(float("inf"))
    return -search.quiesce(child, -chess.MATE, chess.MATE) / 100


def move_table(pos: Unit) -> tuple:
    """(legal moves, feature rows) for the position's side to move."""
    us = pos[chess.SIDE_CELL]
    moves = chess.legal_moves(pos)
    rows = []
    for m in moves:
        child = chess.play(pos, m)
        rows.append(features(child, us, _settled_material(child, us)))
    return moves, rows


def _table_for(args):
    text, move = args
    pos = Unit.from_values(map(decode, text))
    moves, rows = move_table(pos)
    return moves.index(move) if move in moves else -1, rows


MOVE_FEATURES = ["pawn move", "knight move", "bishop move", "rook move", "queen move", "king move",
                 "castles", "develops", "early queen", "centre pawn", "retreat", "advance", "capture",
                 "sacrifice", "sacrifice x development"]


def move_features(pos: Unit, move: tuple, settled: float, development: float) -> list:
    """What kind of move it is: MOVE_FEATURES. settled: material for the mover once the
    captures after the move settle; development: the mover's lead in development after it."""
    board, white, _, _, _, fullmove = chess.parse(pos)
    frm, to, _ = move
    piece = board[frm].upper()
    rank_from, rank_to = (frm // 8, to // 8) if white else (7 - frm // 8, 7 - to // 8)
    kinds = [float(piece == k) for k in "PNBRQK"]
    castles = float(piece == "K" and abs(to - frm) == 2)
    develops = float(piece in "NB" and frm in HOME_MINORS[white])
    early_queen = float(piece == "Q" and fullmove <= 10)
    centre_pawn = float(piece == "P" and to in CENTRE)
    retreat = float(piece != "P" and rank_to < rank_from)
    advance = float(piece != "P" and rank_to > rank_from)
    capture = float(board[to] != ".")
    before = chess.evaluate(board) * (1 if white else -1) / 100
    sacrifice = max(0.0, before - settled - 0.5)                  # material given up, in pawns
    return kinds + [castles, develops, early_queen, centre_pawn, retreat, advance, capture,
                    sacrifice, sacrifice * max(0.0, development)]


def _rows_for(args):
    """Everything learn() needs for one position: the index of Morphy's move, feature rows."""
    text, move = args
    pos = Unit.from_values(map(decode, text))
    moves, rows = move_table(pos)
    full = [r + move_features(pos, m, r[0], r[1]) for m, r in zip(moves, rows)]
    return (moves.index(move) if move in moves else -1), full


def learn(games: list, workers: int = 8, log=print) -> dict:
    """Fit weights for FEATURES + MOVE_FEATURES by maximum likelihood of Morphy's moves
    (softmax over each position's legal moves), and test on games held out from learning.
    The scored positions are cached in tables.pkl, keyed by the positions themselves."""
    import pickle
    from multiprocessing import Pool

    import torch

    samples = [(pos.to_chars(), move, held_out(games[gi]))
               for gi, pos, move, ply in morphy_positions(games) if ply >= 6]
    log(f"{len(samples)} positions where Morphy moved (after the first 6 plies)")
    fingerprint = hashlib.sha256(repr([(t, m) for t, m, _ in samples]).encode()).hexdigest()
    cache = MORPHY_DIR / "tables.pkl"
    tables = None
    if cache.exists():
        stored = pickle.loads(cache.read_bytes())
        if stored.get("fingerprint") == fingerprint and stored.get("features") == FEATURES + MOVE_FEATURES:
            tables = stored["tables"]
    if tables is None:
        with Pool(workers) as pool:
            tables = pool.map(_rows_for, [(t, m) for t, m, _ in samples], chunksize=16)
        cache.write_bytes(pickle.dumps({"fingerprint": fingerprint, "features": FEATURES + MOVE_FEATURES,
                                        "tables": tables}))
    data = [(i, rows, test) for (i, rows), (_, _, test) in zip(tables, samples) if i >= 0 and len(rows) > 1]
    names = FEATURES + MOVE_FEATURES
    train = [(i, torch.tensor(rows, dtype=torch.float32)) for i, rows, test in data if not test]
    test = [(i, torch.tensor(rows, dtype=torch.float32)) for i, rows, test in data if test]
    scale = torch.cat([rows for _, rows in train]).std(0).clamp(min=1e-3)

    def fit(mask):
        w = torch.zeros(len(names), requires_grad=True)
        keep = torch.tensor(mask, dtype=torch.float32)
        optimiser = torch.optim.LBFGS([w], max_iter=300, line_search_fn="strong_wolfe")

        def loss_fn():
            optimiser.zero_grad()
            v = w * keep
            loss = sum(-torch.log_softmax((rows / scale) @ v, 0)[i] for i, rows in train) / len(train)
            loss = loss + 0.005 * (v ** 2).sum()
            loss.backward()
            return loss

        optimiser.step(loss_fn)
        return (w.detach() * keep / scale)

    def accuracy(part, vector):
        top1 = top3 = 0
        for i, rows in part:
            order = torch.argsort(rows @ vector, descending=True).tolist()
            top1 += order[0] == i
            top3 += i in order[:3]
        return round(top1 / len(part), 4), round(top3 / len(part), 4)

    material = torch.zeros(len(names))
    material[0] = 1.0
    positional = fit([1.0] * len(FEATURES) + [0.0] * len(MOVE_FEATURES))
    full = fit([1.0] * len(names))
    report = {
        "positions": {"train": len(train), "test": len(test)},
        "test_top1_top3": {"material only": accuracy(test, material),
                           "position style": accuracy(test, positional),
                           "position + move style": accuracy(test, full)},
        "train_top1_top3": {"position + move style": accuracy(train, full)},
        "chance_top1": round(sum(1 / len(rows) for _, rows in test) / len(test), 4),
    }
    log(json.dumps(report, indent=1))
    return {"weights": dict(zip(names, (round(x, 5) for x in full.tolist()))), "report": report}


# ---------------------------------------------------------------------------
# The engine
# ---------------------------------------------------------------------------

class MorphyEngine:
    """Book moves from Morphy's own games, then a search with his learned judgement."""

    def __init__(self, path: Path = MODEL, depth: int = 4, seconds: float = 5.0):
        header = Unit.peek(path)["extra"]
        self.book = read_book(Unit.load(path, verify=False).to_chars())
        self.weights = [header["weights"][f] for f in FEATURES]
        self.move_weights = [header["weights"].get(f, 0.0) for f in MOVE_FEATURES]
        self.report, self.games = header.get("report", {}), header.get("games")
        self.limits = (depth, seconds, 0)
        self.scale = 100 / max(1e-6, self.weights[0])          # material weight -> 100 per pawn

    def judge(self, pos: Unit) -> int:
        """The position's value for the side to move, in centipawn-like units."""
        to_move = pos[chess.SIDE_CELL]
        mover = features(pos, not to_move)                  # the side that just moved
        return int(-sum(w * f for w, f in zip(self.weights, mover)) * self.scale)

    def move_bonus(self, pos: Unit, move: tuple) -> float:
        """What Morphy liked about the kind of move, in the same units as judge()."""
        us = pos[chess.SIDE_CELL]
        child = chess.play(pos, move)
        settled = _settled_material(child, us)
        development = features(child, us, settled)[1]
        return sum(w * f for w, f in zip(self.move_weights, move_features(pos, move, settled, development))) \
            * self.scale

    def ranked(self, pos: Unit, history: tuple = (), limits=None) -> list:
        """[(score, move)]: the search with his judgement plus his taste in moves."""
        ranked = chess.ranked_moves(pos, 5, history, judge=self.judge, limits=limits or self.limits)
        rescored = [(score + (0 if abs(score) > chess.MATE - 100 else self.move_bonus(pos, m)), m)
                    for score, m in ranked]
        return sorted(rescored, key=lambda x: -x[0])

    def book_move(self, pos: Unit):
        options = self.book.get(chess.key(pos))
        if not options:
            return None
        legal = {chess.uci(m): m for m in chess.legal_moves(pos)}
        options = {m: w for m, w in options.items() if m in legal}
        if not options:
            return None
        pick = random.choices(list(options), weights=list(options.values()))[0]
        return legal[pick]

    def recommend(self, pos: Unit, history: tuple = (), count: int = 3) -> list:
        """Morphy's choices first (from his games), then the best moves by his judgement."""
        legal = {chess.uci(m): m for m in chess.legal_moves(pos)}
        options = []
        played = self.book.get(chess.key(pos), {})
        for move, weight in sorted(played.items(), key=lambda kv: -kv[1]):
            if move in legal:
                options.append((legal[move], f"Morphy played it (weight {weight})"))
        if len(options) < count:
            taken = {m for m, _ in options}
            for score, move in self.ranked(pos, history, limits=(3, 3.0, 0)):
                if move not in taken:
                    options.append((move, f"his style {chess.score_text(score)}"))
                if len(options) >= count:
                    break
        return options[:count]

    def best_move(self, pos: Unit, history: tuple = ()):
        if (move := self.book_move(pos)):
            return move
        ranked = self.ranked(pos, history)
        return ranked[0][1] if ranked else None


@lru_cache(maxsize=1)
def engine() -> MorphyEngine:
    if not MODEL.exists():
        raise FileNotFoundError(f"{MODEL} is missing: run python examples/unit_morphy.py build")
    return MorphyEngine(seconds=2.0 if sys.platform == "emscripten" else 5.0)   # a browser: no threads


def unit_library() -> Path:
    """unit_library/chess beside library/ (or under UNIKOODI_UNITS)."""
    import os
    folder = Path(os.environ.get("UNIKOODI_UNITS") or LIBRARY.parent.parent / "unit_library") / "chess"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def game_title(g: dict) -> str:
    h = g["headers"]
    return f'{h.get("White", "?")} – {h.get("Black", "?")}, {h.get("Site", h.get("Event", ""))} {h.get("Date", "")[:4]}'


def write_units(games: list, log=print) -> None:
    """The chess Units for the viewer (unit_library/chess/), each viewable as 25 x 25 x 25 cubes:

    morphy_games.unit   every Morphy game as its positions, one 125-cell position Unit per
                        5 x 5 x 5 block, a game per 15 625-cell cube (125 positions)
    morphy_engine.unit  the engine's master Unit: its book, one 125-cell record per block,
                        and its learned weights in the header
    masters.unit        all downloaded master games as PGN text
    """
    import shutil

    folder = unit_library()
    cube = 125 * 125
    titles, chunks = [], []
    for g in games:
        pos, positions = g["start"], [g["start"].to_chars()]
        for move in g["moves"]:
            pos = chess.play(pos, move)
            positions.append(pos.to_chars())
        for start in range(0, len(positions), 125):          # a game per cube (rarely two)
            block = [p.ljust(125, EMPTY) for p in positions[start:start + 125]]
            block += [EMPTY * 125] * (125 - len(block))
            chunks.append("".join(block))
            titles.append(game_title(g) + (f" (from ply {start})" if start else ""))
    with UnitWriter(folder / "morphy_games.unit", extra={
            "title": "Paul Morphy's games as positions", "kind": "chess-positions", "games": len(games),
            "part_cells": cube, "sources": ["full-morphy", "pgnmentor"]}, cells=True) as w:
        for chunk in chunks:
            w.write(map(decode, chunk))
    with open(folder / "morphy_games.index.jsonl", "w", encoding="utf-8") as index:  # a title per cube
        for part, title in enumerate(titles):
            index.write(json.dumps({"title": title, "start": part * cube, "length": cube}, ensure_ascii=False) + "\n")
    log(f"wrote {folder / 'morphy_games.unit'}: {len(chunks)} cubes")
    shutil.copyfile(MODEL, folder / "morphy_engine.unit")
    Unit.annotate(folder / "morphy_engine.unit", title="The Morphy engine's master Unit", kind="morphy-engine")
    log(f"wrote {folder / 'morphy_engine.unit'}")
    pgns = sorted((LIBRARY / "games").glob("*.pgn"))
    if pgns:
        count = 0
        with UnitWriter(folder / "masters.unit", extra={
                "title": "Master games (PGN)", "kind": "chess-pgn", "collections": [p.stem for p in pgns],
                "sources": ["pgnmentor"]}) as w:
            for path in pgns:
                text = path.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
                count += text.count("[Event ")
                w.write(text.rstrip() + "\n\n")
        Unit.annotate(folder / "masters.unit", games=count)
        log(f"wrote {folder / 'masters.unit'}: {count} games")


def build(log=print) -> dict:
    games = collect()
    log(f"{len(games)} distinct Morphy games "
        f"({sum(1 for g in games if 'FEN' in g['headers'])} at odds or from a set position)")
    write_pgn(games, MORPHY_DIR / "all_morphy.pgn")
    book = build_book(games)
    log(f"book: {len(book)} positions, {sum(len(m) for m in book.values())} moves")
    learned = learn(games, log=log)
    with UnitWriter(MODEL, extra={"kind": "morphy-engine", "games": len(games), "book_positions": len(book),
                                  "record_cells": RECORD, "features": FEATURES, **learned,
                                  "sources": ["full-morphy", "pgnmentor"], "commercial_use": None},
                    cells=True) as w:
        w.write(map(decode, book_text(book)))
    log(f"saved {MODEL}")
    write_units(games, log)
    return learned


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "play":
        pos = chess.from_fen(" ".join(sys.argv[2:]) or chess.START)
        print(chess.san(pos, engine().best_move(pos)))
    else:
        build()
