"""Local web viewer for traversing Units through training, the finished model and its thinking.

    unikoodi viewer                 # then open http://127.0.0.1:8765
    unikoodi viewer --port 9000

Endpoints (JSON, gzip when the browser accepts it):
    GET  /api/checkpoints   available models/*.pt with stage, step and modification time
    GET  /api/status        training events from models/metrics.jsonl and whether training runs
    GET  /api/sample        {"text", "source"}: a random 15625-character stretch of a digested
                            Wikipedia Unit (unit_library/wikipedia/), else of a book
    GET  /api/books         every book in unit_library/books/: id, title, language, era, copyright
    GET  /api/book?id=&part= one 15625-character part of a book
    POST /api/analyse       {"text", "checkpoint"} -> the Unit's tree per layer, plus focus and guesses
    POST /api/image?mode=   raw picture bytes -> {"text", "colours"}: a 125 x 125 picture Unit
"""
from __future__ import annotations

import argparse
import gzip
import io
import json
import random
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import torch

from .. import paths
from ..emotion import UnitColourer
from ..emotion.config import LABELS, LIB, METRICS, MODEL_DIR, WINDOW
from ..emotion.data import gutenberg_body
from ..unit import HEADER_SIZE, Unit

PAGE = Path(__file__).resolve().parent / "static" / "index.html"
MAX_CHARS = 5 ** 6      # depth-6 Units: exactly the 25 x 25 x 25 cube
EAGER_GUESSES = 5 ** 5  # longer texts get fill-in guesses per window, on demand
UNIT_LIBRARY = paths.units_dir()

CHECKPOINTS = {  # name -> file, in the order the viewer lists them
    "live": "live.pt",
    "pretrain": "pretrain.pt",
    "sft": "sft.pt",
    "final": "emotion_color.pt",
}

_lock = threading.Lock()
_cache: dict = {}  # name -> (mtime, UnitColourer)


def _colourer(name: str) -> UnitColourer:
    path = MODEL_DIR / CHECKPOINTS[name]
    mtime = path.stat().st_mtime
    cached = _cache.get(name)
    if cached and cached[0] == mtime:
        return cached[1]
    c = UnitColourer(path)
    _cache[name] = (mtime, c)
    return c


def checkpoints() -> list:
    out = []
    for name, file in CHECKPOINTS.items():
        path = MODEL_DIR / file
        if not path.exists():
            continue
        info = {"name": name, "mtime": path.stat().st_mtime}
        try:
            with _lock:
                extra = _colourer(name).extra
            info.update(stage=extra.get("stage"), step=extra.get("step"))
        except Exception as e:  # a checkpoint from an older code version, or mid-write
            info["error"] = str(e)
        out.append(info)
    return out


def _alive(pid) -> bool:
    try:
        cmd = Path(f"/proc/{int(pid)}/cmdline").read_bytes()
        return b"train" in cmd and (b"emotion_color.py" in cmd or b"unikoodi" in cmd)
    except (OSError, ValueError, TypeError):
        return False


def status() -> dict:
    events = []
    if METRICS.exists():
        for line in METRICS.read_text(encoding="utf-8").splitlines():
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # line being written right now
    run = next((e for e in reversed(events) if e.get("event") == "run"), None)  # latest (re)start
    return {"events": events, "running": bool(run and _alive(run.get("pid"))),
            "done": any(e.get("event") == "done" for e in events)}


def sample(chars: int = MAX_CHARS) -> dict:
    """A random stretch of real text, starting at an article (or paragraph) boundary.

    Reads a few hundred KB at a random byte offset of a .unit file instead of loading
    the whole Unit, so it is cheap even for all of Wikipedia.
    """
    units = (sorted((UNIT_LIBRARY / "wikipedia").glob("*.unit"))
             or sorted((UNIT_LIBRARY / "books").glob("*.unit")))
    if not units:
        path = random.choice(sorted((LIB / "books").glob("*.txt")))
        body = gutenberg_body(path.read_text(encoding="utf-8", errors="replace"))
        i = random.randrange(0, max(1, len(body) - chars))
        return {"text": body[body.find(". ", i) + 2:][:chars].rstrip(), "source": path.stem}
    path = random.choice(units)
    size = path.stat().st_size
    with open(path, "rb") as f:
        f.seek(random.randint(HEADER_SIZE, max(HEADER_SIZE, size - chars * 8)))
        text = f.read(chars * 8).decode("utf-8", errors="ignore")
    boundary = "\n\n\n" if path.parent.name == "wikipedia" else "\n\n"  # article / paragraph
    start = text.find(boundary)
    text = text[start + len(boundary) if start >= 0 else 0:]
    return {"text": text[:chars].rstrip(), "source": path.stem}


BOOKS = UNIT_LIBRARY / "books"
CHESS = UNIT_LIBRARY / "chess"        # chess Units (examples/unit_morphy.py): ids start with "chess/"
_book_cache: dict = {}  # path -> (mtime, text); one book at a time is plenty


def _library_path(book_id: str) -> Path:
    """The .unit file an id names, only inside unit_library/books or unit_library/chess."""
    root, rel = (CHESS, book_id[6:]) if book_id.startswith("chess/") else (BOOKS, book_id)
    path = (root / rel).resolve()
    if path.suffix != ".unit" or root.resolve() not in path.parents or not path.exists():
        raise ValueError("no such book")
    return path


def _part_titles(path: Path) -> list:
    """Titles per cube from a sibling .index.jsonl whose entries are whole parts, if any."""
    index = path.with_suffix(".index.jsonl")
    if not index.exists():
        return []
    entries = [json.loads(line) for line in index.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not entries or any(e.get("length") != MAX_CHARS for e in entries):
        return []
    return [e.get("title", "") for e in entries]


def books() -> list:
    """Every digested book: id (path under unit_library/books), title, language, era, size."""
    out = []
    for path in sorted(BOOKS.rglob("*.unit")):
        header = Unit.peek(path)
        extra = header["extra"]
        out.append({
            "id": path.relative_to(BOOKS).as_posix(),
            "title": (extra.get("title") or path.stem).split("\n")[0],
            "authors": (extra.get("authors") or extra.get("author") or "").split(";")[0],
            "language": {"English": "en", "Finnish": "fi"}.get(extra.get("language", ""), extra.get("language", "")),
            "era": extra.get("era") or "",
            "copyright": extra.get("copyright", ""),
            "length": header["length"],
            "parts": max(1, -(-header["length"] // MAX_CHARS)),
        })
    for path in sorted(CHESS.glob("*.unit")) if CHESS.exists() else []:
        header = Unit.peek(path)
        extra = header["extra"]
        out.append({
            "id": "chess/" + path.name, "title": extra.get("title") or path.stem,
            "authors": f'{extra.get("games", "")} games' if extra.get("games") else "",
            "language": "chess", "era": extra.get("kind", ""), "copyright": "research use",
            "length": header["length"], "parts": max(1, -(-header["length"] // MAX_CHARS)),
        })
    return out


def book_part(book_id: str, part: int) -> dict:
    """Part `part` (0-based) of a book: MAX_CHARS characters, so it fills one cube."""
    path = _library_path(book_id)
    mtime = path.stat().st_mtime
    cached = _book_cache.get(str(path))
    if not cached or cached[0] != mtime:
        _book_cache.clear()
        cached = _book_cache[str(path)] = (mtime, Unit.load(path, verify=False).text)
    text = cached[1]
    parts = max(1, -(-len(text) // MAX_CHARS))
    part = max(0, min(parts - 1, part))
    extra = Unit.peek(path)["extra"]
    titles = _part_titles(path)
    return {"id": book_id, "title": (extra.get("title") or path.stem).split("\n")[0],
            "part": part, "parts": parts, "start": part * MAX_CHARS,
            "part_title": titles[part] if part < len(titles) else "",
            "chess": book_id.startswith("chess/"),
            "text": text[part * MAX_CHARS:(part + 1) * MAX_CHARS]}


def _slim(node: dict) -> dict:
    """Per-layer copy of a node without the text, which the final layer already carries."""
    out = {k: node[k] for k in ("emotions", "detected", "intensity", "colour", "colour_name",
                                "blend", "palette")}
    if "children" in node:
        out["children"] = [_slim(k) for k in node["children"]]
    return out


def analyse(text: str, name: str) -> dict:
    if not text:
        raise ValueError("enter some text")
    if len(text) > MAX_CHARS:
        raise ValueError(f"text is {len(text)} characters; the viewer handles up to {MAX_CHARS}")
    unit = Unit(text)
    eager = len(text) <= EAGER_GUESSES
    with _lock:
        c = _colourer(name)
        *layers, final = c.analyse_layers(unit, guesses=eager)
        layers = [_slim(t) for t in layers]
    return {
        "checkpoint": name,
        "stage": c.extra.get("stage"),
        "step": c.extra.get("step"),
        "licence_mode": c.extra.get("licence_mode"),
        "commercial_use": c.extra.get("commercial_use"),
        "depth": unit.depth(),
        "guesses": eager,  # otherwise the page asks /api/guesses per 125-character window
        "layers": layers + [final],
        "labels": LABELS,
        "colours": dict(c.palette),
        "thresholds": c.thresholds,
    }


MAX_IMAGE_BYTES = 40 * 1024 * 1024


def picture(data: bytes, mode: str) -> dict:
    """An uploaded picture as a 125 x 125 (depth-6) Unit, plus each character's pixel colour."""
    from ..image import MODES, pixel_order, to_image
    if mode not in MODES:
        raise ValueError(f"mode must be one of {sorted(MODES)}")
    try:
        unit = Unit.from_image(io.BytesIO(data), side=125, mode=mode)
    except Exception as e:  # Pillow raises various errors for files it cannot read
        raise ValueError("that file is not a picture this viewer can read "
                         "(PNG, JPEG, GIF, BMP, WebP, TIFF, AVIF, ...)") from e
    px = to_image(unit).load()
    colours = ["#{:02X}{:02X}{:02X}".format(*px[x, y]) for y, x in pixel_order(125)]
    return {"text": unit.text, "colours": colours, "mode": mode, "depth": unit.depth()}


def window_guesses(text: str, name: str, start: int) -> dict:
    """Fill-in guesses for the 125-character window that starts at `start` (a multiple of 125)."""
    if start % WINDOW or not 0 <= start < len(text):
        raise ValueError(f"start must be a multiple of {WINDOW} inside the text")
    with _lock:
        guesses = _colourer(name).reconstruct(Unit(text[start:start + WINDOW]))
    return {"start": start, "guesses": guesses}


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        if len(body) > 4096 and "gzip" in self.headers.get("Accept-Encoding", ""):
            body = gzip.compress(body, compresslevel=5)  # big trees compress about 10x
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json")

    @property
    def route(self) -> str:
        return urlsplit(self.path).path  # without ?query (e.g. /?layer=0)

    def do_GET(self):
        if self.route in ("/", "/index.html"):
            self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        elif self.route == "/api/checkpoints":
            self._json(checkpoints())
        elif self.route == "/api/status":
            self._json(status())
        elif self.route == "/api/sample":
            self._json(sample())
        elif self.route == "/api/books":
            self._json(books())
        elif self.route == "/api/book":
            q = parse_qs(urlsplit(self.path).query)
            try:
                self._json(book_part(q.get("id", [""])[0], int(q.get("part", ["0"])[0])))
            except ValueError as e:
                self._json({"error": str(e)}, 404)
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        if self.route == "/api/image":
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= MAX_IMAGE_BYTES:
                    raise ValueError(f"send a picture of up to {MAX_IMAGE_BYTES // 2**20} MB")
                mode = parse_qs(urlsplit(self.path).query).get("mode", ["rgb64"])[0]
                return self._json(picture(self.rfile.read(size), mode))
            except ValueError as e:
                return self._json({"error": str(e)}, 400)
        if self.route not in ("/api/analyse", "/api/guesses"):
            return self._json({"error": "not found"}, 404)
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            name = body.get("checkpoint") or "final"
            if name not in CHECKPOINTS or not (MODEL_DIR / CHECKPOINTS[name]).exists():
                return self._json({"error": f"checkpoint '{name}' is not available yet"}, 400)
            if self.route == "/api/guesses":
                self._json(window_guesses(body.get("text", ""), name, int(body.get("start", 0))))
            else:
                self._json(analyse(body.get("text", ""), name))
        except ValueError as e:
            self._json({"error": str(e)}, 400)
        except Exception as e:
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
