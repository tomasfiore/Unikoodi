# unikoodi

**Unicode is a featherweight language for AI models.**

`unikoodi` holds text — and pictures, books, whole encyclopaedias — as **Units**: trees in
which every node has exactly five children. Each leaf is one **cell**: a word, a number, a
boolean, a colour or a unorm. *n* cells are padded to 5^d; every cell has a *path* of *d*
digits 0–4, and nearby cells share branches. Units come with a streaming file format, a
lossless picture codec, corpus tools that turn Wikipedia,
Project Gutenberg and web text into Units, a small emotion → colour model that reads
Units node by node, and a local viewer that shows any Unit as a 25 × 25 × 25 cube.

```python
>>> from unikoodi import Unit
>>> u = Unit("hello world, this is unit")
>>> u.depth(), u.capacity()
(2, 25)
>>> u.path_of(7), u.get((1, 2)), u.get((0,))
((1, 2), 'is', ['hello', ' ', 'world', ',', ' '])
>>> print(u.pretty())
  0: ['hello', ' ', 'world', ',', ' ']
  1: ['this', ' ', 'is', ' ', 'unit']
  2: [None, None, None, None, None]
  3: [None, None, None, None, None]
  4: [None, None, None, None, None]
```

## Install

```bash
pip install unikoodi                 # the Unit core: pure Python, no dependencies
pip install "unikoodi[image]"        # pictures <-> Units           (Pillow, numpy)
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
u.cells                        # ('The', ' ', 'war', ' ', 'took', ' ', 'everything', …, '.')
u.depth()                      # 2 -> 25 cells for 12 words, spaces and marks
u.to_nested()                  # 5 lists of 5 cells
u.span((1,))                   # (5, 5): the second branch covers cells 5..9
u.subunit((0,))                # Unit('The war took')
u.with_subunit((1,), Unit("Z"))
u.split(); Unit.merge(u.split(), depth=u.depth()) == u

u.map(str.upper); u.zip_with(other, lambda a, b: a if a == b else "?")
u.reduce(lambda cells: sum(c is not None for c in cells), sum)   # bottom-up over the tree
u.diff(other); u.patch(u.diff(other)) == other
u.level_similarity(other)      # share of identical nodes at each level
u.find("war")                  # paths where the words of "war" start: [(0, 2)]
u.digest()                     # stable SHA-256
```

Text is split into runs of letters and digits, runs of whitespace and single punctuation
marks, so `u.text` (the word cells joined) always gives the text back.
`Unit.from_chars(text)` makes one cell per character instead.

### Cells

A cell holds a **word** (any non-empty string), an **int** of any size, a **bool**, a
**colour** (`Colour`, RGB or RGBA), a **unorm** (a float 0.0–1.0) or **nothing** (`None`).
Kinds never mix — `1`, `True` and `1.0` are different cells — and every Unit operation
applies to all of them:

```python
from unikoodi import Colour, Unit
u = Unit.from_values([3, True, 0.5, "a", None, Colour.parse("#ff8800"), 10**12])
u.values()[:7]               # [3, True, 0.5, 'a', None, Colour('#ff8800'), 1000000000000]
u.value((0, 1)); u.with_value((0, 1), False); u[5]           # by path or by index
u.with_values_at({0: 4, 3: "b"})   # many cells changed at once: one new Unit, not one per cell
u.map(lambda v: v + 1 if type(v) is int else v)
u.kinds()                    # {'int': 2, 'bool': 1, 'unorm': 1, 'word': 1, 'empty': 1, 'colour': 1}
```

### `.unit` files

```python
u.save("text.unit")                         # 4096-byte JSON header + UTF-8 text (or packed cells)
Unit.load("text.unit")                      # checks length and checksum
Unit.peek("text.unit")                      # header only: length, depth, body, sha256, extra
Unit.annotate("text.unit", colour="#E01E1E80")   # rewrite header metadata in place

from unikoodi import UnitWriter
with UnitWriter("big.unit", extra={"source": "my corpus"}) as w:
    for piece in pieces:
        w.write(piece)                      # stream text of any size
with UnitWriter("values.unit", cells=True) as w:
    w.write([1, 2, None, True])             # or cells of any kind
```

A Unit of words is stored as its plain text; any other Unit as packed cells, where a run of
empty or repeated cells takes a few bytes. Files from before word cells (format 1, one
character per cell) still load, and `unikoodi corpus upgrade <folder>` turns them into word
Units in place: the text stays as it is, only the header and the index are rewritten.

The format is specified in [docs/unit-format.md](docs/unit-format.md). A virtual machine
whose whole state is one Unit is planned in [docs/unit-vm.md](docs/unit-vm.md).

### Pictures

```python
u = Unit.from_picture("painting.jpg")                # any size, every pixel kept
u.to_picture().save("back.png")                      # identical pixels
u = Unit.from_image("photo.jpg")                     # or fitted: 125 x 125 Colour cells, 64 colours
u.to_image(scale=4).save("small.png")
```

```bash
unikoodi picture painting.jpg --check --png --out painting.unit
```

Row and column digits are interleaved in each path, so every two levels split the picture
into a 5 × 5 grid. `from_picture` is a lossless codec built on the tree: each cell is a 5 × 5
pixel tile — one `Colour` cell when the tile is flat, otherwise one big `int` holding the
tile's pixels, predicted from their neighbours and Rice-coded (see
[`unikoodi/picture.py`](src/unikoodi/picture.py)). On paintings it comes out about a quarter
smaller than an optimised PNG. `from_image` is lossy: it fits the picture into a
5^m square, one palette `Colour` per pixel.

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
text is NFC-normalised. Each document's index entry gives its character offset (for
streaming) and its first word cell and path. Large collections are written in shards of 5¹²
characters, and digestion stops cleanly before the disk fills.

Raw data goes in `library/`, digested Units in `unit_library/`, models in `models/` — all
relative to the working directory, or set `UNIKOODI_HOME`, `UNIKOODI_DATA`,
`UNIKOODI_UNITS`, `UNIKOODI_MODEL_DIR`. Download scripts:
[`scripts/download_library.sh`](scripts/download_library.sh) (resumable, never splices two
versions of a file) and [`scripts/download_world_books.py`](scripts/download_world_books.py).

## The emotion → colour model

A small transformer over a Unit's word cells whose position signal is each word's Unit path.
Each word's vector is built from its characters (no word is ever unknown, and Finnish
inflections share their stem's letters) plus a hashed embedding of the word itself. It reads
one 125-word branch at a time, guesses hidden words from a 16 000-word vocabulary, and gives **every node** of a Unit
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
unikoodi emotion train                 # language pretraining -> supervised -> REINFORCE (hours on CPU)
unikoodi emotion train --resume        # continue after a crash or reboot, bit-for-bit
unikoodi emotion analyse "The war took everything I loved." --html out.html
unikoodi corpus colour unit_library/books   # write each book's emotion colour into its header
```

```python
from unikoodi import Unit
from unikoodi.emotion import UnitColourer
c = UnitColourer("models/emotion_color.pt")
tree = c.analyse("…")                  # nested like Unit("…"): emotions, colour, palette per node
c.colour_tree("…")                     # same shape as Unit("…").to_nested(), #RRGGBBAA each word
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

Traverse any Unit node by node; step through the model's layers; see which words it
attends to and what it guesses for hidden ones; follow training live; and view a
depth-6 Unit — 15 625 words, or a picture — as a 25 × 25 × 25 cube.

**A demo for any website.** [`web/viewer-demo/`](web/viewer-demo/) is a small static version
of the viewer: no server and no model. It shows Wikipedia articles as Units, node by node, with
the emotions the model read in every node, saved once by
[`scripts/export_viewer_demo.py`](scripts/export_viewer_demo.py):

```bash
python scripts/export_viewer_demo.py       # the best model x a set of articles per digested wiki
cd web/viewer-demo && python -m http.server # try it at http://localhost:8000
```

Commit `web/viewer-demo/data/` and upload the folder to any static host. The article texts
are Wikipedia's (CC BY-SA 4.0); the page links each to its source.

**book…** opens the library — every book in `unit_library/books/`, searchable by title or
author and filterable by language and copyright — and loads a book one 15 625-word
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

**Unit Racer** ([`examples/unit_racer.py`](examples/unit_racer.py)) is a top-down race against
three computer drivers on a generated circuit. Its monitor is a depth-8 Unit of exactly
625 × 625 cells (paths interleave row and column digits, like a picture Unit), painted through
a palette Unit of `Colour` cells; every process (track, input, drivers, physics, contact, race
control, render) takes Units and returns Units, and the side panel shows them like a process
monitor. The race is a distance on the road, not a number of laps: every car must drive five
circuit lengths of road, and only driving on the tarmac counts, so a car that cuts across the
grass or spins into the sand loses that ground and may need an extra lap to finish.

```bash
python examples/unit_racer.py          # a menu: 1 or 2 players, easy / normal / hard / expert drivers
python examples/unit_racer.py --players 2 --difficulty hard   # P1 arrows, P2 WASD
python examples/unit_racer.py --lengths 2                     # a shorter race: two lengths of road
```

**Unit Hopper** ([`examples/unit_hopper.py`](examples/unit_hopper.py)) is an endless runner for
when the network is down: a moose runs along the shore of a Finnish lake, hopping saplings,
spruces and woodpiles, then mosquitoes, and ducking loons, on a shore that keeps getting faster.
Behind it the lake lies still, the far shore's spruce forest and its red sauna cabin mirrored in
it; the sun sets red, and the night brings the moon, stars and northern lights. Its state
(height, vertical speed, distance run in field cells) and its four obstacle slots are Units, and
every frame is a depth-10 field Unit with the far shore and clouds drifting behind at their own
speeds. Space, ↑ or W jumps; ↓ or S ducks.

```bash
python examples/unit_hopper.py         # a menu: play, or watch the computer
python examples/unit_arcade.py hopper  # in the arcade window
```

The arcade window sizes itself to the screen and draws the field from its cells: at 625 × 625
it shows every fifth cell each way (a stride over the Unit's text), larger it reads the cell
under each pixel, and `Z` opens a lens on the cells under the mouse at full resolution. A
cell's index in the Unit is a row part plus a column part, so frames are drawn straight
into Unit order in a few milliseconds. In Unit Breaker the slate moves to the cell (1/3125 of
the field): the mouse steers it, the wheel nudges it one cell, and a tap of an arrow key moves
it one cell, faster the longer the key is held.

**Unit Kart** ([`examples/unit_kart.py`](examples/unit_kart.py)) is a kart race seen from just
behind your kart, drawn on a screen of ASCII characters, with a 3D engine underneath. Karts,
item boxes, trees, tyre walls and the start gate are models made of boxes, placed in metres; the
camera is a real camera, and every cell of the screen casts a ray: one that meets the ground
plane reads the track's surface where it lands (the sweep of the road to the horizon), one that
meets a model is shaded by the face it hits, and a depth buffer keeps the nearest. Ramps throw
karts into the air over a creek, with their shadows left on the ground. Six drivers race three
laps on three circuits (a meadow, desert dunes, a frozen line with ice); Space hops, and held
through a turn it drifts, charging a mini-turbo; item boxes give a Turbo, an Orb that runs along
the track to the kart ahead, or a Slick to drop behind.

The same engine draws a second screen, of **unipixels**: every cell a colour and an opacity,
painted like an LED panel and laid over the previous frame at its opacity, so the haze, sparks
and flames are see-through and leave a glow. Each frame is a set of Units (the characters and
their foreground and background colour codes, or one code per unipixel), and the codes index
palette Units of `Colour` cells: 240 colours, and for unipixels each of them at eight opacities.
A kart's state is a Unit too, its position seven base-5 digits per axis in centimetres
(`Layout`'s fixed-point fields). `V` changes the view (behind, the driver's seat, high), `T` the
screen.

```bash
python examples/unit_kart.py                     # a menu over a race the computer drives
python examples/unit_kart.py --screen unipixel --track 2
python examples/unit_kart.py --demo              # a computer race, printed as ASCII frames
```

**Unipixels everywhere.** `F2` (or the PIX button on a touch screen) turns the whole arcade, the
chooser and every game, into a screen of unipixels ([`examples/unitpixel.py`](examples/unitpixel.py)):
square cells, each with a colour and an opacity, laid over the previous frame at that opacity like
an LED panel with a little phosphor glow (a moving ball leaves a short trail). Every game draws its
own unipixel screen straight onto the grid, about 200 cells across, rather than shrinking its
ordinary one: Unit Kart from its 3D engine, the others in 2D with `Pixels` (shapes, gradients and
a 3 × 5 pixel font, in any colour and opacity). Sprites are drawn apart and laid on with a dark
outline, and they and the text stay crisp while the scenery is dithered. So Hopper shows the lake
shore across the whole screen in full colour, Chess has pixel-art pieces on a wooden board, the
Racer follows your car with a camera over the textured track and a minimap, and Breaker, Rally
and the chooser are lit and shaded. Every frame is a Unit of palette codes, and the codes index
a palette Unit of 1 920 `Colour` cells (240 colours, each at 8 opacities). The switch is shared,
so it stays on from game to game; `examples/unitscreen.py` draws a picture of your monitor (or
any picture) the same way.

**Sound and gamepads.** Every game in the arcade has sound effects, all synthesized in
[`examples/unitsound.py`](examples/unitsound.py) from tones, sweeps and noise (there are no sound
files). The games themselves stay silent: each names the sounds a frame calls for by comparing the
game before and after it (`sounds(before, after)`), and the arcade plays them; F8 mutes. Gamepads
([`examples/unitpad.py`](examples/unitpad.py)) steer like the arrow keys, A acts as space or Enter,
Start pauses and Back returns to the menu; in Unit Racer a second pad drives player 2. The chooser
takes ↑/↓ and Enter as well as numbers and clicks.

**In a web browser.** The arcade also runs as a web page, built with
[pygbag](https://pygame-web.github.io/) (pygame-ce and Python compiled to WebAssembly). The
games are the same code: their loops are async, so the browser draws between frames.

```bash
pip install pygbag
scripts/build_web.sh            # -> build/unit-arcade/ (index.html, the game package, an icon)
scripts/build_web.sh --serve    # ... and try it at http://localhost:8000
```

Upload the files in `build/unit-arcade/` to a folder of any static web host (for example
`https://example.org/arcade/`). The page loads the Python runtime, numpy and pygame-ce from
pygbag's CDN; a click starts it. Records are kept in the browser's localStorage. In a browser
the chess engine thinks between frames (there are no threads), for at most two seconds a move.

**On a phone.** Every game can be played by touch. Once the screen is touched, buttons appear
over the game ([`examples/unittouch.py`](examples/unittouch.py)): a D-pad or a steering pair
bottom left, the game's actions bottom right (GO, LAUNCH, JUMP and DUCK, GAS, BRAKE, DRIFT and
ITEM), pause and back along the top. Every finger is followed on its own, so you can steer and
accelerate at once. A tap anywhere else is a click: it picks a game, a chess square or a menu
line (any dialog line that starts with a key, such as "1  play White" or "space  play", can be
tapped), and dragging over Unit Breaker's field steers the slate. The web page holds still for
the fingers (no pinch zoom or scrolling) and asks to be turned sideways when the phone is upright.
`python examples/unit_arcade.py --touch` shows the buttons on the desktop too.

**Unit Chess** (`python examples/unit_chess.py`, or the window) keeps every position in one
125-cell Unit: the 64 squares as one-character words, then bool and digit cells for the side
to move, castling rights, en-passant file and clocks; a move makes a new position Unit and a repetition is a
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
  cells.py       cell kinds, words, Colour, packing      (no dependencies)
  picture.py     pictures <-> Units, lossless             [image]
  image.py       pictures fitted into Units, lossy        [image]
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
