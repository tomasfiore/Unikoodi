"""Local web viewer for traversing Units through training, the finished model and its thinking.

    unikoodi viewer                 # then open http://127.0.0.1:8765
    unikoodi viewer --port 9000

Endpoints (JSON, gzip when the browser accepts it):
    GET  /api/checkpoints        models/*.pt the viewer knows: stage, step, modification time, or the
                                 reason a file cannot be used (an old character model)
    GET  /api/status?since=n     training events from models/metrics.jsonl after the first n, the
                                 total count, and whether training runs
    GET  /api/sample             {"text", "source"}: a random stretch of up to 15625 words of a
                                 digested Wikipedia Unit (unit_library/wikipedia/), else of a book
    GET  /api/books              every book in unit_library/books/ and chess/: id, title, size, ...
    GET  /api/book?id=&part=     one part of a book: 15625 cells, one cube
    POST /api/analyse            {"text", "checkpoint", "chars"} -> the model's readings of the Unit
                                 (see `analyse`); the text's words are its cells, or with "chars"
                                 its characters
    POST /api/guesses            {"text", "checkpoint", "chars", "start"} -> fill-in guesses for one
                                 125-cell window
    POST /api/image?mode=        raw picture bytes -> {"text", "colours"}: a 125 x 125 picture Unit
    GET  /talk                   talk through Units: your cube and Claude's (unikoodi.talk)
    GET  /api/talk?since=n       the messages from n on: author, text, cells
    POST /api/talk               {"text", "paint": {cell: "#rrggbb"}} -> your message, saved as a Unit
    POST /api/face?checkpoint=   raw picture bytes -> a picture-reading model's emotions for the face,
                                 after each layer, and its focus on each of the picture's 125 branches
"""
from __future__ import annotations

import argparse
import gzip
import io
import itertools
import json
import random
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
import torch

from .. import paths, talk
from ..cells import TOKEN, tokenize
from ..emotion import UnitColourer
from ..emotion.config import EMOTION_COLOURS, EMOTION_SLOTS, LABELS, LIB, METRICS, MODEL_DIR, WINDOW
from ..emotion.data import gutenberg_body
from ..unit import HEADER_SIZE, Unit

PAGE = Path(__file__).resolve().parent / "static" / "index.html"
TALK_PAGE = PAGE.with_name("talk.html")
CUBE = 5 ** 6           # depth-6 Units: exactly the 25 x 25 x 25 cube, 15625 cells
EAGER_GUESSES = 5 ** 5  # bigger Units get fill-in guesses per window, when the page asks
MAX_IMAGE_BYTES = 40 * 1024 * 1024
UNIT_LIBRARY = paths.units_dir()
BOOKS = UNIT_LIBRARY / "books"
CHESS = UNIT_LIBRARY / "chess"          # chess Units (examples/unit_morphy.py): ids start with "chess/"

CHECKPOINTS = {  # name -> file under models/, in the order the viewer lists them
    "live": "live.pt",
    "pretrain": "pretrain.pt",
    "sft": "sft.pt",
    "final": "emotion_color.pt",
    # the research model (text and faces), trained into models/research/
    "research live": "research/live.pt",
    "research sft": "research/sft.pt",
    "research final": "research/emotion_color.pt",
}


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

_model_lock = threading.Lock()   # one model pass at a time: the viewer must not starve training
_models: dict = {}               # name -> (mtime, UnitColourer or the error loading it)


def _colourer(name: str) -> UnitColourer:
    """The checkpoint's model, loaded once per version of the file. A file that cannot be
    used (a character model from before word cells) is remembered as such until it changes,
    so the page's polling does not load it again and again."""
    path = MODEL_DIR / CHECKPOINTS[name]
    mtime = path.stat().st_mtime
    cached = _models.get(name)
    if not cached or cached[0] != mtime:
        try:
            cached = (mtime, UnitColourer(path))
        except ValueError as e:
            cached = (mtime, e)
        _models[name] = cached
    if isinstance(cached[1], Exception):
        raise cached[1]
    return cached[1]


def checkpoints() -> list:
    out = []
    for name, file in CHECKPOINTS.items():
        path = MODEL_DIR / file
        if not path.exists():
            continue
        info = {"name": name, "mtime": path.stat().st_mtime}
        try:
            with _model_lock:
                c = _colourer(name)
            info.update(stage=c.extra.get("stage"), step=c.extra.get("step"), pictures=c.model.pictures,
                        licence_mode=c.extra.get("licence_mode"))
        except Exception as e:  # an old character model, or a file being replaced
            info.update(error=str(e), old="character model" in str(e))
        out.append(info)
    return out


def emotion_colours(licence_mode) -> dict:
    """Each label's colour as shown ({"name", "hex"}), and the colour output it was trained as
    ("output"): only a commercial model has those, as there every output stands for one emotion."""
    commercial = licence_mode == "commercial"
    return {label: {"name": name, "hex": hexcode, "output": EMOTION_SLOTS[label] if commercial else None}
            for label, (name, hexcode) in EMOTION_COLOURS.items()}


# ---------------------------------------------------------------------------
# Training status
# ---------------------------------------------------------------------------

def _alive(pid) -> bool:
    try:
        cmd = Path(f"/proc/{int(pid)}/cmdline").read_bytes()
        return b"train" in cmd and (b"emotion_color.py" in cmd or b"unikoodi" in cmd)
    except (OSError, ValueError, TypeError):
        return False


def status(since: int = 0) -> dict:
    """Training events after the first `since` (the page keeps the earlier ones). When the file
    has fewer than `since` (a new run started), all of them, with "reset"."""
    events = []
    if METRICS.exists():
        for line in METRICS.read_text(encoding="utf-8").splitlines():
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # the line being written right now
    run = next((e for e in reversed(events) if e.get("event") == "run"), None)   # latest (re)start
    reset = since > len(events)
    return {"events": events if reset else events[since:], "total": len(events), "reset": reset,
            "running": bool(run and _alive(run.get("pid"))),
            "done": any(e.get("event") == "done" for e in events)}


# ---------------------------------------------------------------------------
# Texts: samples, books and pictures
# ---------------------------------------------------------------------------

def sample(cells: int = CUBE) -> dict:
    """A random stretch of real text, up to `cells` words, from an article (or paragraph) start.

    Reads a few hundred KB at a random offset of a .unit file instead of loading the whole
    Unit, so it is cheap even for all of Wikipedia.
    """
    units = (sorted((UNIT_LIBRARY / "wikipedia").glob("*.unit"))
             or sorted(BOOKS.glob("*.unit")))
    if not units:
        path = random.choice(sorted((LIB / "books").glob("*.txt")))
        words = tokenize(gutenberg_body(path.read_text(encoding="utf-8", errors="replace")))
        i = random.randrange(0, max(1, len(words) - cells))
        while i < len(words) and words[i] != ".":
            i += 1
        return {"text": "".join(words[i + 2:i + 2 + cells]).rstrip(), "source": path.stem}
    path = random.choice(units)
    size, span = path.stat().st_size, cells * 8 * 4  # about 8 characters a word, up to 4 bytes each
    with open(path, "rb") as f:
        f.seek(random.randint(HEADER_SIZE, max(HEADER_SIZE, size - span)))
        text = f.read(span).decode("utf-8", errors="ignore")
    boundary = "\n\n\n" if path.parent.name == "wikipedia" else "\n\n"  # article / paragraph
    start = text.find(boundary)
    text = text[start + len(boundary) if start >= 0 else 0:]
    return {"text": "".join(tokenize(text)[:cells]).rstrip(), "source": path.stem}


def _library_path(book_id: str) -> Path:
    """The .unit file an id names, only inside unit_library/books or unit_library/chess."""
    root, rel = (CHESS, book_id[6:]) if book_id.startswith("chess/") else (BOOKS, book_id)
    path = (root / rel).resolve()
    if path.suffix != ".unit" or root.resolve() not in path.parents or not path.exists():
        raise ValueError("no such book")
    return path


def _cells_are_chars(header: dict) -> bool:
    """Whether the viewer shows a file one character per cell: format 1, or typed cells (chess)."""
    return header["format"] == 1 or header["body"] == "cells"


def _book_entry(header: dict, book_id: str, **fields) -> dict:
    return {"id": book_id, "length": header["length"], "chars": _cells_are_chars(header),
            "parts": max(1, -(-header["length"] // CUBE)), **fields}


def books() -> list:
    """Every digested book and chess Unit: id, title, authors, language, era, copyright, size."""
    out = []
    for path in sorted(BOOKS.rglob("*.unit")):
        header = Unit.peek(path)
        extra = header["extra"]
        language = extra.get("language", "")
        out.append(_book_entry(
            header, path.relative_to(BOOKS).as_posix(),
            title=(extra.get("title") or path.stem).split("\n")[0],
            authors=(extra.get("authors") or extra.get("author") or "").split(";")[0],
            language={"English": "en", "Finnish": "fi"}.get(language, language),
            era=extra.get("era") or "", copyright=extra.get("copyright", "")))
    for path in sorted(CHESS.glob("*.unit")) if CHESS.exists() else []:
        header = Unit.peek(path)
        extra = header["extra"]
        out.append(_book_entry(
            header, "chess/" + path.name, title=extra.get("title") or path.stem,
            authors=f'{extra["games"]} games' if extra.get("games") else "",
            language="chess", era=extra.get("kind", ""), copyright="research use"))
    return out


_book_lock = threading.Lock()
_book: dict = {}   # the book being read: path, mtime, its text, where each part starts, chars


def _open_book(path: Path) -> dict:
    """The book's text, and where each CUBE-cell part starts in it (cached for one book).

    A text body is split every CUBE words; the words are counted by the regular expression
    engine itself (islice skips matches without Python looking at them), so even the 39 M words
    of the master games take a few seconds."""
    mtime = path.stat().st_mtime
    with _book_lock:
        if _book.get("path") == path and _book.get("mtime") == mtime:
            return _book
        header = Unit.peek(path)
        chars = _cells_are_chars(header)
        if header["format"] == 2 and header["body"] == "cells":
            text = Unit.load(path, verify=False).to_chars()
        else:
            with open(path, "rb") as f:
                f.seek(HEADER_SIZE)
                text = f.read().decode("utf-8")
        if chars:
            starts = list(range(0, len(text), CUBE))
        else:
            starts = [0] + [m.start() for m in itertools.islice(TOKEN.finditer(text), CUBE, None, CUBE)]
        _book.clear()
        _book.update(path=path, mtime=mtime, text=text, starts=starts + [len(text)], chars=chars,
                     header=header)
        return _book


def _part_titles(path: Path) -> list:
    """Titles per cube from a sibling .index.jsonl whose entries are whole parts, if any."""
    index = path.with_suffix(".index.jsonl")
    if not index.exists():
        return []
    entries = [json.loads(line) for line in index.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not entries or any(e.get("cells", e.get("length")) != CUBE for e in entries):
        return []
    return [e.get("title", "") for e in entries]


def book_part(book_id: str, part: int) -> dict:
    """Part `part` (0-based) of a book: CUBE cells, one cube.

    "text" is the part's cells joined; "chars" says they are characters (chess cells) rather
    than words, so the page asks for the text to be read one character per cell.
    """
    path = _library_path(book_id)
    book = _open_book(path)
    parts = len(book["starts"]) - 1
    part = max(0, min(parts - 1, part))
    extra = book["header"]["extra"]
    titles = _part_titles(path)
    return {"id": book_id, "title": (extra.get("title") or path.stem).split("\n")[0],
            "part": part, "parts": parts, "start": part * CUBE,
            "part_title": titles[part] if part < len(titles) else "",
            "chess": book_id.startswith("chess/"), "chars": book["chars"],
            "text": book["text"][book["starts"][part]:book["starts"][part + 1]]}


def picture(data: bytes, mode: str) -> dict:
    """An uploaded picture as a 125 x 125 (depth-6) Unit: one character per pixel and its colour."""
    from ..image import MODES, to_characters
    if mode not in MODES:
        raise ValueError(f"mode must be one of {sorted(MODES)}")
    try:
        unit = Unit.from_image(io.BytesIO(data), side=125, mode=mode)
    except Exception as e:  # Pillow raises various errors for files it cannot read
        raise ValueError("that file is not a picture this viewer can read "
                         "(PNG, JPEG, GIF, BMP, WebP, TIFF, AVIF, ...)") from e
    colours = [c.hex.upper() for c in unit.cells]
    return {"text": to_characters(unit, mode), "colours": colours, "mode": mode, "depth": unit.depth()}


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def _unit(text: str, chars: bool) -> Unit:
    """The Unit the viewer analyses: the text's words, or (chars) one cell per character."""
    if not text:
        raise ValueError("enter some text")
    unit = Unit.from_chars(text) if chars else Unit(text)
    if len(unit) > CUBE:
        raise ValueError(f"the text is {len(unit):,} {'characters' if chars else 'words'}; "
                         f"the viewer handles up to {CUBE:,} cells")
    return unit


def _permille(values: np.ndarray) -> list:
    """Probabilities as whole thousandths, flattened: a tenth of the JSON of the floats."""
    return np.rint(values * 1000).astype(np.int16).ravel().tolist()


def analyse(text: str, name: str, chars: bool = False) -> dict:
    """The model's readings of a Unit, as arrays the page turns into nodes itself.

        cells        the Unit's cells (null for an empty one)
        layers[k]    after layer k (0 = embeddings): "emo" and "col", one flat list per tree level
                     (0 = root ... depth-1 = leaf lists), 9 labels or 11 colour outputs per node
                     in path order, as thousandths
        focus        each cell's weight in its window's root pooling, final layer, thousandths
        guesses      [word, probability] per cell, or null: then the page asks /api/guesses per
                     125-cell window
        palette      [name, hex] per colour output, as shown; emotion_colours: each label's colour
    """
    unit = _unit(text, chars)
    eager = len(unit) <= EAGER_GUESSES
    with _model_lock:
        c = _colourer(name)
        r = c.readings(unit, focus=True, guesses=eager)
    return {
        "checkpoint": name,
        "stage": c.extra.get("stage"),
        "step": c.extra.get("step"),
        "licence_mode": c.extra.get("licence_mode"),
        "commercial_use": c.extra.get("commercial_use"),
        "depth": r.depth,
        "chars": chars,
        "cells": list(r.cells),
        "layers": [{"emo": [_permille(a) for a in r.emo[k]], "col": [_permille(a) for a in r.col[k]]}
                   for k in sorted(r.emo)],
        "focus": _permille(r.focus[:len(r.cells)]),
        "guesses": r.guesses,
        "labels": LABELS,
        "palette": [list(entry) for entry in c.palette],
        "emotion_colours": emotion_colours(c.extra.get("licence_mode")),
        "thresholds": c.thresholds,
    }


def face(data: bytes, name: str) -> dict:
    """A picture-reading model's view of a face: the picture as a 125 x 125 grey picture Unit, read
    as one window of its 125 depth-3 branches. Emotions and colour weights of the whole face after
    each layer (thousandths), and each branch's weight in the final pooling (focus)."""
    from ..emotion.faces import picture_tokens
    try:
        unit = Unit.from_image(io.BytesIO(data), side=125, mode="gray256")
    except Exception as e:  # Pillow raises various errors for files it cannot read
        raise ValueError("that file is not a picture this viewer can read") from e
    with _model_lock:
        c = _colourer(name)
        if not c.model.pictures:
            raise ValueError(f"checkpoint '{name}' reads words only; choose a research checkpoint")
        with torch.no_grad():
            x = torch.as_tensor(picture_tokens(unit)).unsqueeze(0)
            states, mask = c.model.encoder(x, all_states=True)
            emo, col = [], []
            for h in states:
                pooled, _ = c.model.pool(h, mask, h.shape[1])
                e, k = c.model.heads(pooled)
                emo.append(_permille(e[0, 0].sigmoid().numpy()))
                col.append(_permille(k[0, 0].softmax(-1).numpy()))
            score = c.model.pool_score(states[-1][0]).squeeze(-1).softmax(-1)
            focus = _permille((score / score.max()).numpy())
    return {"checkpoint": name, "emo": emo, "col": col, "focus": focus, "labels": LABELS,
            "palette": [list(entry) for entry in c.palette], "thresholds": c.thresholds,
            "emotion_colours": emotion_colours(c.extra.get("licence_mode")),
            "licence_mode": c.extra.get("licence_mode")}


def window_guesses(text: str, name: str, start: int, chars: bool = False) -> dict:
    """Fill-in guesses for the 125-cell window that starts at cell `start` (a multiple of 125)."""
    cells = _unit(text, chars).cells
    if start % WINDOW or not 0 <= start < len(cells):
        raise ValueError(f"start must be a multiple of {WINDOW} inside the Unit")
    with _model_lock:
        guesses = _colourer(name).reconstruct(list(cells[start:start + WINDOW]))
    return {"start": start, "guesses": guesses}


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        if len(body) > 4096 and "gzip" in self.headers.get("Accept-Encoding", ""):
            body = gzip.compress(body, compresslevel=5)
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200):
        self._send(code, json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
                   "application/json")

    def _query(self) -> dict:
        return {k: v[0] for k, v in parse_qs(urlsplit(self.path).query).items()}

    @property
    def route(self) -> str:
        return urlsplit(self.path).path  # without ?query (e.g. /?layer=0)

    def do_GET(self):
        q = self._query()
        try:
            if self.route in ("/", "/index.html"):
                return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            if self.route in ("/talk", "/talk.html"):
                return self._send(200, TALK_PAGE.read_bytes(), "text/html; charset=utf-8")
            routes = {
                "/api/checkpoints": checkpoints,
                "/api/status": lambda: status(int(q.get("since", 0))),
                "/api/sample": sample,
                "/api/books": books,
                "/api/book": lambda: book_part(q.get("id", ""), int(q.get("part", 0))),
                "/api/talk": lambda: talk.messages(int(q.get("since", 0))),
            }
            if self.route not in routes:
                return self._json({"error": "not found"}, 404)
            self._json(routes[self.route]())
        except ValueError as e:
            self._json({"error": str(e)}, 404 if self.route == "/api/book" else 400)
        except Exception as e:  # noqa: BLE001 - the page shows it
            self._json({"error": f"{type(e).__name__}: {e}"}, 500)

    def do_POST(self):
        try:
            size = int(self.headers.get("Content-Length", 0))
            if self.route == "/api/image":
                if not 0 < size <= MAX_IMAGE_BYTES:
                    raise ValueError(f"send a picture of up to {MAX_IMAGE_BYTES // 2**20} MB")
                return self._json(picture(self.rfile.read(size), self._query().get("mode", "rgb64")))
            if self.route == "/api/face":
                if not 0 < size <= MAX_IMAGE_BYTES:
                    raise ValueError(f"send a picture of up to {MAX_IMAGE_BYTES // 2**20} MB")
                name = self._query().get("checkpoint", "")
                if name not in CHECKPOINTS or not (MODEL_DIR / CHECKPOINTS[name]).exists():
                    raise ValueError(f"checkpoint '{name}' is not available yet")
                return self._json(face(self.rfile.read(size), name))
            if self.route not in ("/api/analyse", "/api/guesses", "/api/talk"):
                return self._json({"error": "not found"}, 404)
            body = json.loads(self.rfile.read(size) or b"{}")
            if self.route == "/api/talk":
                return self._json(talk.send(str(body.get("text", "")), body.get("paint") or {}, author="you"))
            name = body.get("checkpoint") or "final"
            if name not in CHECKPOINTS or not (MODEL_DIR / CHECKPOINTS[name]).exists():
                raise ValueError(f"checkpoint '{name}' is not available yet")
            text, chars = body.get("text", ""), bool(body.get("chars"))
            if self.route == "/api/guesses":
                return self._json(window_guesses(text, name, int(body.get("start", 0)), chars))
            self._json(analyse(text, name, chars))
        except ValueError as e:
            self._json({"error": str(e)}, 400)
        except Exception as e:  # noqa: BLE001 - the page shows it
            self._json({"error": f"{type(e).__name__}: {e}"}, 500)

    def log_message(self, fmt, *args):
        pass


def main(argv=None):
    ap = argparse.ArgumentParser(prog="unikoodi viewer",
                                 description="Local web viewer for Units and the emotion model.")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--threads", type=int, default=2,
                    help="CPU threads for the model (kept low so training keeps its speed)")
    args = ap.parse_args(argv)
    torch.set_num_threads(args.threads)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Unit viewer on http://127.0.0.1:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
