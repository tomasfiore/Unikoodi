# unikoodi

**Unicode is a featherweight language for AI models.**

`unikoodi` holds text — and pictures, books, whole encyclopaedias — as **Units**: trees in
which every node has exactly five children. A text of length *n* is padded to 5^d
characters; every character has a *path* of *d* digits 0–4, and nearby characters share
branches. Units come with a streaming file format, corpus tools that turn Wikipedia,
Project Gutenberg and web text into Units, a small emotion → colour model that reads
Units node by node, and a local viewer that shows any Unit as a 25 × 25 × 25 cube.

```python
>>> from unikoodi import Unit
>>> u = Unit("hello world, this is unit")
>>> u.depth(), u.capacity()
(2, 25)
>>> u.path_of(7), u.get((1, 2)), u.get((0,))
((1, 2), 'o', ['h', 'e', 'l', 'l', 'o'])
>>> print(u.pretty())
  0: 'hello'
  1: ' worl'
  2: 'd, th'
  3: 'is is'
  4: ' unit'
```

## Install

```bash
pip install unikoodi                 # the Unit core: pure Python, no dependencies
pip install "unikoodi[image]"        # pictures <-> Units           (Pillow)
pip install "unikoodi[corpus]"       # Wikipedia / parquet corpora  (mwparserfromhell, pyarrow)
pip install "unikoodi[emotion]"      # the emotion -> colour model  (PyTorch)
pip install "unikoodi[all]"          # everything, including the viewer
```

For the CPU-only PyTorch build: `pip install torch --index-url https://download.pytorch.org/whl/cpu` first.
Python 3.10+.

## Units

```python
from unikoodi import Unit

u = Unit("The war took everything I loved.")
u.depth()                      # 3  -> 125 cells
u.to_nested()                  # 5 lists of 5 lists of 5 characters
u.span((1,))                   # (25, 25): the second branch covers characters 25..49
u.subunit((0,))                # Unit('The war took everything I')
u.with_subunit((1,), Unit("Z"))
u.split(); Unit.merge(u.split(), depth=u.depth()) == u

u.map(str.upper); u.zip_with(other, lambda a, b: a if a == b else "?")
u.reduce(lambda chars: sum(c != " " for c in chars), sum)    # bottom-up over the tree
u.diff(other); u.patch(u.diff(other)) == other
u.level_similarity(other)      # share of identical nodes at each level
u.find("war")                  # paths where "war" starts
u.digest()                     # stable SHA-256
```

### Typed cells

Leaf cells can also hold an **integer 0–5**, a **boolean**, a **unorm** (0.0–1.0 in 256
steps) or **nothing**, each stored as one Private Use Area character, so text and values mix
freely and every Unit operation still applies:

```python
u = Unit.from_values([3, True, 0.5, "a", None])
u.values()[:5]               # [3, True, 0.50196…, 'a', None]  (padding reads as None)
u.value((0,)); u.with_value((1,), False); u.nested_values()
u.map_values(lambda v: min(5, v + 1) if type(v) is int else v)
u.kinds()                    # {'int': 1, 'bool': 1, 'unorm': 1, 'char': 1, 'empty': 1}
```

### `.unit` files

```python
u.save("text.unit")                         # 4096-byte JSON header + UTF-8 text
Unit.load("text.unit")                      # checks length and checksum
Unit.peek("text.unit")                      # header only: length, depth, pad, sha256, extra
Unit.annotate("text.unit", colour="#E01E1E80")   # rewrite header metadata in place

from unikoodi import UnitWriter
with UnitWriter("big.unit", extra={"source": "my corpus"}) as w:
    for piece in pieces:
        w.write(piece)                      # stream text of any size
```

The format is specified in [docs/unit-format.md](docs/unit-format.md). A virtual machine
whose whole state is one Unit is planned in [docs/unit-vm.md](docs/unit-vm.md).

### Pictures

```python
u = Unit.from_image("photo.jpg")                     # 125 x 125 px, 64 colours -> depth-6 Unit
u = Unit.from_image("photo.png", side=625, mode="rgb4096")
u.to_image(scale=4).save("back.png")
```

Row and column digits are interleaved in each path, so every two levels split the picture
into a 5 × 5 grid. A 125 × 125 picture is 15 625 characters (15.6 KB in `rgb64`, plain ASCII).

## Corpora

```bash
unikoodi corpus wiki simplewiki            # a Wikipedia dump -> one Unit + article index
unikoodi corpus books                      # Project Gutenberg books -> one Unit each
unikoodi corpus books --world              # the multilingual set (55 languages)
unikoodi corpus dataset tinystories        # tinystories | fineweb-edu | openwebtext -> sharded Units
unikoodi corpus article unit_library/wikipedia/simplewiki.unit "Finland"
unikoodi corpus stats   unit_library/wikipedia/fiwiki.unit
unikoodi info unit_library/books/kalevala_fi.unit
```

```python
from unikoodi.corpus import iter_articles
for entry, text in iter_articles("unit_library/wikipedia/simplewiki.unit"):
    entry["title"], entry["path"]          # streamed: memory stays small for any size
```

Wikipedia markup (templates, references, tables, files, categories, reference sections in
English and Finnish) is removed; Gutenberg books keep their paragraphs and verse lines;
text is NFC-normalised. Large collections are written in shards of 5¹² characters, and
digestion stops cleanly before the disk fills.

Raw data goes in `library/`, digested Units in `unit_library/`, models in `models/` — all
relative to the working directory, or set `UNIKOODI_HOME`, `UNIKOODI_DATA`,
`UNIKOODI_UNITS`, `UNIKOODI_MODEL_DIR`. Download scripts:
[`scripts/download_library.sh`](scripts/download_library.sh) (resumable, never splices two
versions of a file) and [`scripts/download_world_books.py`](scripts/download_world_books.py).

## The emotion → colour model

A ~2 M-parameter character transformer whose position signal is each character's Unit
path. It reads one 125-character branch at a time and gives **every node** of a Unit
probabilities for Plutchik's eight emotions (+ neutral), a colour `#RRGGBBAA` whose alpha is
the emotional intensity, and the weight of each of eleven colours. Colour is inferred from
the predicted emotions; by default every emotion has its own colour:

| emotion | colour | | emotion | colour |
|---|---|---|---|---|
| anger | red `#E01E1E` | | sadness | midnight blue `#191970` |
| anticipation | violet `#8F00FF` | | surprise | orange `#FF8C00` |
| disgust | moss green `#8A9A5B` | | trust | calm green `#5DBB8A` |
| fear | dark red `#8B0000` | | neutral | gray `#808080` |
| joy | yellow `#FFD700` | | | |

The table is `unikoodi.emotion.config.EMOTION_COLOURS`. The model's colour head has eleven
outputs (the NRC lexicon's colours); a commercially trained model learns each emotion as one
of them (`EMOTION_SLOTS`), and `palette()` shows each output in its emotion's colour — so the
colours can be changed without retraining. Models trained with `--licence research` learned
the NRC lexicon's real colours and keep them.

```bash
unikoodi emotion train                 # language pretraining -> supervised -> REINFORCE (~3.5 h on CPU)
unikoodi emotion train --resume        # continue after a crash or reboot, bit-for-bit
unikoodi emotion analyse "The war took everything I loved." --html out.html
unikoodi corpus colour unit_library/books   # write each book's emotion colour into its header
```

```python
from unikoodi import Unit
from unikoodi.emotion import UnitColourer
c = UnitColourer("models/emotion_color.pt")
tree = c.analyse(Unit("…"))            # nested like the Unit: emotions, colour, palette per node
c.colour_tree(Unit("…"))               # same shape as unit.to_nested(), #RRGGBBAA per character
c.analyse_layers(Unit("…"))            # the reading after each transformer layer
```

It is trained on English and Finnish only; colours for other languages are marked
unreliable. Short neutral Wikipedia sentences (`--neutral-sentences`) and emotion-aware
balancing of the smaller Finnish data keep it from reading plain Finnish as emotional.
BRIGHTER (SemEval-2025) adds human-labelled English for anger, fear, joy, sadness and
surprise; datasets that leave labels out carry a label mask, so missing labels are neither
trained nor scored as absent. Expect modest accuracy (XED's own BERT baseline reaches macro-F1 ≈ 0.53).

## Viewer

```bash
unikoodi viewer        # http://127.0.0.1:8765
```

Traverse any Unit node by node; step through the model's layers; see which characters it
attends to and what it guesses for hidden groups; follow training live; and view a
depth-6 Unit — text or a picture — as a 25 × 25 × 25 cube.

**book…** opens the library — every book in `unit_library/books/`, searchable by title or
author and filterable by language and copyright — and loads a book one 15 625-character
part (one full cube) at a time, with ◀ ▶ to page through it. Bookmarks:
`?book=kalevala_fi.unit&part=2`, `?books` (open the picker), `?sample`, `?layer=0#1.3`.

## Games

Two small games in [`examples/`](examples/) show Units as live data: the playing field is a
depth-10 Unit of 3125 × 3125 cells (9.8 million) drawn every frame, the game state is a Unit
of typed cells (a position is five base-5 digits, so two positions *are* a path), and the
score digits are Units of booleans. The game measures the field in 25 × 25 units of
125 × 125 cells — one branch four levels down — and a terminal shows one character per unit.

```bash
python examples/unit_rally.py          # two paddles: 1 player vs the computer (5 levels) or 2 players
python examples/unit_breaker.py        # a slate and a wall of blocks: 5 levels, up to 5 lives
pip install "unikoodi[games]"          # pygame, for the graphical window:
python examples/unit_arcade.py         # both games in a window, with real held keys
```

The window shows the field one level up (625 × 625: every fifth cell each way, a stride over
the Unit's text) and `Z` opens a lens on the cells under the mouse at full resolution. A
cell's index in the Unit is a row part plus a column part, so frames are drawn straight
into Unit order in a few milliseconds.

**Unit Chess** (`python examples/unit_chess.py`, or the window) keeps every position in one
125-cell Unit: the 64 squares as characters, then typed cells for the side to move, castling
rights, en-passant file and clocks; a move makes a new position Unit and a repetition is a
repeated Unit. The rules are complete (checked by perft against the published counts), the
computer plays at five strengths, and level 6 is **Paul Morphy**: an engine that opens with
the moves Morphy chose in his own games and otherwise searches with an evaluation learned
from 439 of his games (The Full Morphy plus PGN Mentor, de-duplicated) (`python examples/unit_morphy.py build`). Master
games downloaded by `scripts/download_chess.py` can be replayed move by move. Press `H` for
recommendations: the engine (or Morphy, after `A`) suggests three moves as numbered arrows,
and you play one with `1`–`3` or make your own. `L` on the menu limits the advice: each
player may ask the engine 5 times and Morphy 5 times a game, and each ask covers one move.

The build also writes chess Units for the viewer (`unit_library/chess/`), each one a stack of
25 × 25 × 25 cubes in which a 5 × 5 × 5 block is a 125-cell position Unit: **Morphy's games**
(one cube per game, a block per position, in order), **the engine's master Unit** (its book:
a block per position Morphy faced, with the move he chose; the learned weights in the
header) and **all master games** as PGN text. Open them with **book…** in the viewer; the
cube colours pieces, squares and typed cells.

**Unit Cubes** (`python examples/unit_cubes.py`) puts two 25 × 25 × 25 cubes — two depth-6
Units in the viewer's layout — face to face: every tick a 3D cellular automaton reads both
Units and writes two new ones, two species fight across the shared face, and a slow tide
sweeps the border from one cube into the other. Rotate, peel layers off, uncouple the
cubes or drop invaders in, and watch the Units' distance and level similarity live.

`U` shows the Units while you play. In Unit Breaker the blocks are a 125-cell Unit — the
field's tree cut three levels down, one cell per block, and each block is the 625 × 125-cell
branch under its path: one contiguous slice of the field. Records are kept in
`~/.local/share/unikoodi/arcade.unit` (set `UNIKOODI_ARCADE` to move it).

## Data and licences

`unikoodi` is MIT-licensed and ships code only. Its scripts download data under the data's
own terms, and the emotion model is only as usable as the data it was trained on, so
training is **commercially safe by default**:

| data | licence | commercial use | used by |
|---|---|---|---|
| GoEmotions | Apache 2.0 | ✅ keep the notice | default training |
| XED (en, fi) | CC BY 4.0 | ✅ attribution | default training |
| BRIGHTER (English) | CC BY 4.0 | ✅ attribution | default training |
| Project Gutenberg books | public domain (US) | ✅ if every author **and translator** died > 70 years ago | default training (only those) |
| Wikipedia | CC BY-SA 4.0 | ✅ redistributed text keeps CC BY-SA | default training (neutral prose) |
| FineWeb-Edu | ODC-By 1.0 | ✅ attribution | corpus tools |
| TinyStories | CDLA-Sharing 1.0 | ✅ shared data keeps the licence | corpus tools |
| OpenWebText | CC0 label, copyrighted pages | ⚠️ unclear | corpus tools (not training) |
| Lichess puzzles | CC0 1.0 | ✅ | chess data (`scripts/download_chess.py`) |
| PGN Mentor games, The Full Morphy | free downloads, no licence stated | ⚠️ unclear | chess replays, the Morphy engine (research) |
| dair-ai/emotion | "educational and research purposes only" | ❌ | `--licence research` only |
| NRC Colour / Emotion lexicons | non-commercial research | ❌ (commercial licence from NRC) | `--licence research` only |

- `unikoodi emotion train` (licence mode `commercial`) uses only the ✅ sources; colours come
  from the emotions (`EMOTION_COLOURS`) instead of the NRC lexicon.
  `--licence research` adds dair-ai/emotion and the NRC lexicons — those weights are for
  non-commercial research only.
- Every checkpoint records its licence mode, sources and `commercial_use` (read them with
  `unikoodi.emotion.model.load(path)[3]`); the viewer shows whether commercial use is allowed.
- Books carry a `copyright` field in their `.unit` header — `public domain`, `us only` or
  `copyrighted` (files marked "COPYRIGHTED Project Gutenberg eBook") — from every listed
  person's death year (`unikoodi.licences.book_copyright`). `scripts/download_world_books.py`
  fetches only `public domain` books unless given `--copyright any`.
- Attributions to keep are in [NOTICE](NOTICE); the machine-readable registry is
  `unikoodi.licences.SOURCES`. This is a record of the sources' stated terms, not legal advice.

## Layout

```
src/unikoodi/
  unit.py        Unit, UnitWriter, .unit files            (no dependencies)
  image.py       pictures <-> Units                       [image]
  paths.py       data / unit / model folders
  corpus/        text cleaning, sources, writers, streaming, analysis   [corpus]
  emotion/       config, data, model, train, analyse                    [emotion]
  viewer/        server + static page                                   [viewer]
  cli.py         the `unikoodi` command
examples/        games whose state and screen are Units: unit_rally.py, unit_breaker.py
                 (terminal), unit_arcade.py (window, [games]), unitgame.py (shared)
scripts/         dataset downloads
tests/           unit tests (optional parts skip when their extra is missing)
docs/            file format, Unit VM plan
```

## Development

```bash
python -m venv .venv && . .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
python -m unittest discover -s tests -t .
ruff check src tests scripts examples
python -m build                # sdist + wheel in dist/
```

See [CONTRIBUTING.md](CONTRIBUTING.md). Released under the [MIT licence](LICENSE).
