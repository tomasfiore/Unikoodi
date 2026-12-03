"""Download chess material into library/chess/: books, famous games and tactics puzzles.

    python scripts/download_chess.py              # everything
    python scripts/download_chess.py books games  # or some of: books games morphy puzzles

books    Project Gutenberg's chess books (instruction, strategy, endgames, history), each with
         its copyright status from every listed person's death year, like the other books:
         "public domain" (life+70: usable everywhere) or "us only".
games    Game collections of the great masters and every world champion from PGN Mentor
         (pgnmentor.com, "free of charge"). Game moves are facts, but the collections carry no
         licence, so they are marked "unclear" and are not used for commercial training.
morphy   Tim Krabbé's "The Full Morphy": all 415 surviving games of Paul Morphy (253 regular,
         156 at odds, 6 positions), after Maroczy (1909) and Sergeant (1916, 1930), plus the 59
         from serious events. Offered as free downloads; no licence stated ("unclear", as above).
puzzles  The Lichess puzzle database: about 5 million tactics puzzles (position, solution,
         rating, themes), CC0 public domain. Kept zstd-compressed (~300 MB).

Every download is resumable and skipped when already complete; library/chess/manifest.json
records what came from where under which terms.
"""
from __future__ import annotations

import csv
import json
import re
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

from unikoodi import paths
from unikoodi.licences import book_copyright

OUT = paths.data_dir() / "chess"
CATALOG = paths.data_dir() / "books" / "world" / "pg_catalog.csv"
GUTENBERG = "https://gutenberg.pglaf.org"
PGN_MENTOR = "https://www.pgnmentor.com/players"
PUZZLES = "https://database.lichess.org/lichess_db_puzzle.csv.zst"
FULL_MORPHY = "https://timkr.home.xs4all.nl/ChessTutor"
AGENT = {"User-Agent": "unikoodi-downloader/0.1 (research)"}

# Gutenberg numbers of books about playing chess (the catalogue's "chess" subject also
# lists fiction, plays and memoirs, left out here).
BOOKS = [78804, 16377, 33870, 5614, 4913, 15201, 55278, 4542, 4902, 34180, 10672, 36821, 61410, 60420]

# The romantic era, the classical masters, every world champion, and modern stars.
PLAYERS = [
    "DeLaBourdonnais", "McDonnell", "Staunton", "Anderssen", "Morphy", "Zukertort", "Blackburne",
    "Steinitz", "Chigorin", "Tarrasch", "Lasker", "Pillsbury", "Janowski", "Maroczy", "Schlechter",
    "Marshall", "Rubinstein", "Spielmann", "Capablanca", "Nimzowitsch", "Reti", "Alekhine",
    "Bogoljubow", "Euwe", "Flohr", "Fine", "Reshevsky", "Botvinnik", "Keres", "Najdorf", "Smyslov",
    "Bronstein", "Geller", "Tal", "Petrosian", "Stein", "Polugaevsky", "Spassky", "Fischer",
    "Korchnoi", "Larsen", "Karpov", "Kasparov", "Ivanchuk", "PolgarJ", "Kramnik", "Anand",
    "Topalov", "Morozevich", "Hou", "Carlsen", "Caruana", "Nakamura", "Ding", "Gukesh",
]


def fetch(url: str, dest: Path, tries: int = 4) -> bool:
    """Download url to dest (via a .part file, resuming it), True when complete."""
    if dest.exists():
        return True
    part = dest.with_name(dest.name + ".part")
    for attempt in range(tries):
        try:
            have = part.stat().st_size if part.exists() else 0
            req = urllib.request.Request(url, headers={**AGENT, **({"Range": f"bytes={have}-"} if have else {})})
            with urllib.request.urlopen(req, timeout=60) as r, open(part, "ab" if r.status == 206 else "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            part.rename(dest)
            return True
        except Exception as e:  # network trouble: wait and resume
            print(f"  retry {attempt + 1}/{tries} {url}: {e}", flush=True)
            time.sleep(5 * (attempt + 1))
    return False


def books(manifest: dict):
    folder = OUT / "books"
    folder.mkdir(parents=True, exist_ok=True)
    catalogue = {int(r["Text#"]): r for r in csv.DictReader(open(CATALOG, encoding="utf-8"))} \
        if CATALOG.exists() else {}
    for number in BOOKS:
        dest = folder / f"pg{number}.txt"
        ok = fetch(f"{GUTENBERG}/cache/epub/{number}/pg{number}.txt", dest)
        row = catalogue.get(number, {})
        header = dest.read_text(encoding="utf-8", errors="replace")[:5000] if ok else ""
        manifest["books"][str(number)] = {
            "file": f"books/{dest.name}", "title": row.get("Title", "").replace("\n", " "),
            "authors": row.get("Authors", ""), "language": row.get("Language", ""),
            "copyright": book_copyright(row.get("Authors"), header), "source": "gutenberg", "complete": ok,
        }
        print(f"book {number}: {'ok' if ok else 'FAILED'} · {manifest['books'][str(number)]['copyright']} · "
              f"{manifest['books'][str(number)]['title'][:60]}", flush=True)


def games(manifest: dict):
    folder = OUT / "games"
    folder.mkdir(parents=True, exist_ok=True)
    for name in PLAYERS:
        archive = folder / f"{name}.zip"
        ok = fetch(f"{PGN_MENTOR}/{name}.zip", archive)
        count = 0
        if ok:
            with zipfile.ZipFile(archive) as z:
                for member in z.namelist():
                    if member.lower().endswith(".pgn"):
                        target = folder / Path(member).name
                        if not target.exists():
                            target.write_bytes(z.read(member))
                        count += len(re.findall(rb"^\[Event ", target.read_bytes(), re.M))
        manifest["games"][name] = {"file": f"games/{name}.pgn", "games": count, "source": "pgnmentor",
                                   "complete": ok}
        print(f"games {name}: {count} games" if ok else f"games {name}: FAILED", flush=True)
        time.sleep(1)  # be gentle with a small site


def morphy(manifest: dict):
    folder = OUT / "morphy"
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("morphy", "pmorphy"):
        archive = folder / f"{name}.zip"
        ok = fetch(f"{FULL_MORPHY}/{name}.zip", archive)
        count = 0
        if ok:
            with zipfile.ZipFile(archive) as z:
                for member in z.namelist():
                    if member.lower().endswith(".pgn"):
                        target = folder / f"{name}.pgn"
                        target.write_bytes(z.read(member))
                        count += len(re.findall(rb"^\[Event ", target.read_bytes(), re.M))
        manifest.setdefault("morphy", {})[name] = {"file": f"morphy/{name}.pgn", "games": count,
                                                   "source": "full-morphy", "complete": ok}
        print(f"morphy {name}: {count} games" if ok else f"morphy {name}: FAILED", flush=True)


def puzzles(manifest: dict):
    folder = OUT / "puzzles"
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / "lichess_db_puzzle.csv.zst"
    ok = fetch(PUZZLES, dest)
    manifest["puzzles"] = {"file": f"puzzles/{dest.name}", "source": "lichess-puzzles", "complete": ok,
                           "bytes": dest.stat().st_size if ok else 0}
    print(f"puzzles: {'ok' if ok else 'FAILED'}", flush=True)


def main(argv=None):
    parts = (argv if argv is not None else sys.argv[1:]) or ["books", "games", "morphy", "puzzles"]
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "manifest.json"
    manifest = json.loads(path.read_text()) if path.exists() else {}
    manifest.setdefault("books", {})
    manifest.setdefault("games", {})
    for part in parts:
        {"books": books, "games": games, "morphy": morphy, "puzzles": puzzles}[part](manifest)
        path.write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    total = sum(g["games"] for g in manifest["games"].values())
    print(f"done: {len(manifest['books'])} books, {total} games in {len(manifest['games'])} collections, "
          f"puzzles {'yes' if manifest.get('puzzles', {}).get('complete') else 'no'}")


if __name__ == "__main__":
    main()
