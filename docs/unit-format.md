# Units and the `.unit` file format

## The structure

A **Unit** holds a string as a tree in which every inner node has exactly five
children and every leaf list holds five characters.

- A text of length `n` gets the smallest **depth** `d ≥ 1` with `5**d ≥ n`; it is padded
  with the pad character (default `" "`) to exactly `5**d` cells.
- Every cell has a **path**: `d` digits `0–4`, outermost first. The path of cell `i` is
  `i` written in base 5 with `d` digits, so `Unit.path_at(7, 2) == (1, 2)`.
- A path of length `k < d` names a **branch** holding `5**(d-k)` consecutive cells:
  `Unit.span(path) == (start, size)`.
- Nearby characters share branches: the 125 characters of a depth-3 branch are
  contiguous text.

| depth | cells | example |
|---|---|---|
| 1 | 5 | a word |
| 3 | 125 | a sentence — the window the emotion model reads |
| 6 | 15 625 | a short story, or a 125 × 125 picture (the viewer's cube) |
| 13 | 1 220 703 125 | all of Simple English Wikipedia (296 M characters) |

Units are immutable; every operation returns a new Unit.

## Typed cells

A leaf cell is one character, and characters from Unicode's Private Use Area (never used
by ordinary text) store typed values, so a Unit can mix text and values:

| value | characters | read back as |
|---|---|---|
| integer 0 … 5 | U+E000 … U+E005 | `int` |
| `False` / `True` | U+E010 / U+E011 | `bool` |
| unorm 0.0 … 1.0 | U+E100 … U+E1FF (256 levels, `k / 255`) | `float` |
| empty | U+E0FF | `None` |
| anything else | itself | `str` |

Padding past the end of the text also reads as `None`. `Unit.from_values`, `values`,
`value(path)`, `with_value`, `nested_values`, `map_values` and `kinds` work with values;
`unikoodi.cells.encode` / `decode` convert single cells. All structural operations and
the file format are unchanged, because typed cells are ordinary characters.

## Pictures

`Unit.from_image` fits a picture into `5**m × 5**m` pixels (one character each) and
interleaves row and column digits in each path: `(y1, x1, y2, x2, …, ym, xm)`. Every two
levels therefore split an area of the picture into a 5 × 5 grid, and each depth-2 node is
a 5 × 5 pixel tile. Pixel alphabets (they never overlap and never contain the pad):

| mode | colours | characters | bytes/pixel |
|---|---|---|---|
| `rgb64` | 2 bits per channel, dithered from 125 px | Base64 letters `A–Z a–z 0–9 + /` | 1 |
| `rgb4096` | 4 bits per channel | U+4E00 … U+5DFF | 3 |
| `gray256` | 8-bit grey | Braille U+2800 … U+28FF | 3 |

## The `.unit` file

```
UNIT/1 {"length": 295807745, "depth": 13, "pad": " ", "sha256": "…", "extra": {…}}␠␠␠…␤
<the text, UTF-8>
```

- **Header:** exactly 4096 bytes: the magic `UNIT/1 `, one JSON object, spaces, and a
  final newline. `length` is in characters, `sha256` is over the UTF-8 text.
- **`extra`:** free metadata (source, title, language, era, emotion colour, …). Because
  the header has a fixed size it can be rewritten in place: `Unit.annotate(path, key=value)`.
- **Text:** UTF-8, unpadded (padding is implied by `depth`).

Readers can look at the header alone (`Unit.peek`) and stream the text without loading
it (`unikoodi.corpus.iter_chunks`). `Unit.load` verifies length and checksum.

## Digested collections

A collection of documents (articles, books, stories) is one `.unit` file — or several
shards of `5**12` characters — plus an index next to it:

```
simplewiki.unit
simplewiki.index.jsonl     {"title": "Finland", "start": 865405, "length": 12852, "path": [0, 0, 0, …]}
```

Documents are `Title\n\nbody` (or just the body), separated by `\n\n\n`. `path` is the
Unit path of the document's first character at the file's final depth.
`unikoodi.corpus.iter_articles(path)` streams `(entry, text)` pairs in file order.
