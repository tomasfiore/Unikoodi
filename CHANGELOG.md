# Changelog

All notable changes are listed here. The project follows [Semantic Versioning](https://semver.org/).

## [0.1.0] — unreleased

First public version.

### Added
- `Unit`: immutable 5-ary tree of cells — paths, branches, split/merge, map/zip/reduce,
  diff/patch, level similarity, search, JSON, compact bytes, SHA-256 digest.
- Cells (`unikoodi.cells`): every leaf holds a word, an int of any size, a bool, a `Colour`
  (RGB/RGBA, from hex codes), a unorm (0.0–1.0) or nothing. Text becomes word cells (runs of
  letters and digits, runs of whitespace, single marks) and joins back exactly;
  `Unit.from_values`, `Unit.from_chars`, `values`, `value`, `with_value`, `kinds`, `to_chars`.
- `.unit` file format 2: fixed 4096-byte JSON header, then plain UTF-8 text for Units of
  words or packed cells (run-length coded) for the rest; `UnitWriter` streams either,
  `Unit.peek`, `Unit.annotate` (in-place header metadata), checksum verification. Format 1
  files (one character per cell) still load; `unikoodi corpus upgrade` converts them in place.
- Lossless pictures (`Unit.from_picture`, `Unit.to_picture`, `unikoodi picture`): 5 × 5 pixel
  tiles on an interleaved-path grid, flat tiles as one `Colour` cell, the rest predicted
  (median edge detector) and Rice-coded into one int cell per tile.
- Fitted pictures (`Unit.from_image`, `Unit.to_image`): a 5^m square of palette `Colour`
  cells in `rgb64` / `rgb4096` / `gray256`; `image.to_characters` for text models.
- `scripts/download_pictures.py`: public-domain paintings and film stills from Wikimedia,
  with each file's licence recorded.
- `unikoodi.corpus`: Wikipedia, Project Gutenberg (55 languages), TinyStories, FineWeb-Edu and
  OpenWebText into Units with article indexes; sharding, disk guard, streaming readers,
  statistics, emotion analysis and colour annotation.
- `unikoodi.emotion`: a transformer over a Unit's word cells (each word read from its
  characters plus a hashed word embedding) with three-stage training (masked-word
  pretraining, supervised emotions + colours, REINFORCE), exact resume, versioned
  checkpoints, per-node and per-layer analysis, word fill-in guesses.
- `unikoodi viewer`: local web viewer with tree traversal, layer-by-layer "thinking",
  live training charts and a 25 × 25 × 25 cube for text and pictures; a book picker
  (search, language and copyright filters) that pages through any book in
  `unit_library/books/` one 15 625-word part at a time.
- `examples/unit_racer.py`: a racing game whose 625 × 625 monitor is a depth-8 Unit and whose
  every process (track, input, drivers, physics, contact, race, render) maps Units to Units.
  Races are a distance driven on the road (off-road driving does not count), not laps.
- Unit Kart (`examples/unit_kart.py`, in the arcade and its web build): a kart race on a screen of
  ASCII characters over a 3D engine (a ray per cell: the ground plane, box models, a depth buffer),
  with a second screen of unipixels (a colour and an opacity each); three circuits, six drivers,
  hops, drifts and mini-turbos, items, ramps, a minimap, an engine sound that follows the speed,
  records of the best race times.
- Phone and tablet play for every game (`examples/unittouch.py`): on-screen buttons with
  multi-touch, taps as clicks, tappable menu lines; a phone-friendly web page.
- `Layout` fields of kind `("fixed", digits, step, low)`: numbers to a step in base-5 digit cells
  (new ones start at 0 when 0 is in range).
- Unit Arcade: synthesized sound effects for every game (`examples/unitsound.py`; each game's
  `sounds(before, after)` names them, F8 mutes), gamepad support (`examples/unitpad.py`), and a
  chooser driven by ↑/↓ and Enter. Unit Rally starts a one-player match on space or Enter; Unit
  Hopper hops low on a tap and high on a hold, and a key held through a bonk no longer restarts
  the run.
- Unit Hopper (`examples/unit_hopper.py`, also in the arcade and its web build): an endless
  runner — hop crystals, duck drones — whose state, obstacles and frames are Units; its best
  run is kept in the records Unit (`hopper_best`).
- Unit Arcade in a web browser: `scripts/build_web.sh` builds it with pygbag into
  `build/unit-arcade/`, a static page for any web host (async game loops, bundled fonts,
  records in localStorage, chess thinking without threads).
- Unit Breaker: a screen-sized, higher-resolution field, and a slate that moves to the cell
  (mouse, wheel, and arrow keys that start at one cell and speed up).
- `unikoodi` command line.
- Commercially safe by default: `unikoodi.licences` records every data source's licence;
  emotion training uses only commercially usable data (GoEmotions, XED, public-domain books,
  Wikipedia) with colours taken from the emotions, and `--licence research` opts into the
  non-commercial dair-ai/emotion and NRC lexicons. Checkpoints record their sources and
  whether commercial use is allowed; the viewer shows it.
- Emotion colours: anger red, anticipation violet, disgust moss green, fear dark red, joy
  yellow, sadness midnight blue, surprise orange, trust calm green, neutral gray
  (`EMOTION_COLOURS`); `palette()` maps a model's colour outputs to them, so commercial models
  need no retraining when the colours change.
- Training: short neutral Wikipedia sentences (`--neutral-sentences`) and emotion-aware
  Finnish balancing against the "short Finnish text is emotional" bias; per-language
  false-emotion-on-neutral metrics.
- `examples/`: Unit Rally and Unit Breaker, games whose field (a depth-10 Unit of
  3125 × 3125 cells), state, blocks and records are Units; terminal versions and
  `unit_arcade.py`, a pygame window for both with a full-resolution lens (`[games]` extra).
- `examples/unit_chess.py`: chess with every position a 125-cell Unit — complete rules
  (perft-verified), a five-level computer, master-game replays, terminal and window;
  `examples/unit_morphy.py`: a Morphy-style engine (opening book from his games as a Unit of
  80-cell records, evaluation learned from his moves). `scripts/download_chess.py`: chess
  books, 105 000 master games, all of Morphy's games, 5 million Lichess puzzles. Chess Units
  for the viewer's cube (Morphy's games, the engine's book, the master games) and a
  "characters (chess)" cube colouring; move recommendations (H) in the chess game, and a
  limited-advice mode (L on the menu: each player may ask the engine and Morphy 5 times a game).
- `examples/unit_cubes.py`: two depth-6 Unit cubes interacting live across a shared face
  (3D cellular automaton with competing species and a tide), pygame window or headless.
- Emotion training: BRIGHTER English (SemEval-2025 Task 11, CC BY 4.0) as a commercially
  usable source; per-item label masks so labels a dataset does not annotate are left out
  of the loss, the RL reward, F1 and threshold tuning.
- `docs/unit-vm.md`: architecture plan for a virtual machine whose state is one Unit.
- Book copyright status (`public domain` / `us only` / `copyrighted`) from every author's and
  translator's death year and Gutenberg's COPYRIGHTED marker; the world-books downloader
  fetches only life+70 public-domain books by default. NOTICE file with attributions.
