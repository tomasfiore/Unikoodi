# Changelog

All notable changes are listed here. The project follows [Semantic Versioning](https://semver.org/).

## [0.1.0] — unreleased

First public version.

### Added
- `Unit`: immutable 5-ary tree over a string — paths, branches, split/merge, map/zip/reduce,
  diff/patch, level similarity, search, numeric codes, JSON, SHA-256 digest.
- Typed leaf cells (`unikoodi.cells`): integers 0–5, booleans, unorms (256 levels) and empty
  cells stored as Private Use Area characters; `Unit.from_values`, `values`, `value`,
  `with_value`, `nested_values`, `map_values`, `kinds`.
- `.unit` file format: fixed 4096-byte JSON header plus UTF-8 text; `UnitWriter` for streaming,
  `Unit.peek`, `Unit.annotate` (in-place header metadata), checksum verification.
- Pictures as Units (`Unit.from_image`, `Unit.to_image`) with interleaved row/column paths and
  `rgb64` / `rgb4096` / `gray256` alphabets.
- `unikoodi.corpus`: Wikipedia, Project Gutenberg (55 languages), TinyStories, FineWeb-Edu and
  OpenWebText into Units with article indexes; sharding, disk guard, streaming readers,
  statistics, emotion analysis and colour annotation.
- `unikoodi.emotion`: a Unit-path character transformer with three-stage training
  (masked-group pretraining, supervised emotions + colours, REINFORCE), exact resume,
  versioned checkpoints, per-node and per-layer analysis.
- `unikoodi viewer`: local web viewer with tree traversal, layer-by-layer "thinking",
  live training charts and a 25 × 25 × 25 cube for text and pictures; a book picker
  (search, language and copyright filters) that pages through any book in
  `unit_library/books/` one 15 625-character part at a time.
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
