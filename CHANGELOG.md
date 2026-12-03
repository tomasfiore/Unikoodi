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
  Wikipedia) with Plutchik-based emotion colours, and `--licence research` opts into the
  non-commercial dair-ai/emotion and NRC lexicons. Checkpoints record their sources and
  whether commercial use is allowed; the viewer shows it.
- Book copyright status (`public domain` / `us only` / `copyrighted`) from every author's and
  translator's death year and Gutenberg's COPYRIGHTED marker; the world-books downloader
  fetches only life+70 public-domain books by default. NOTICE file with attributions.
