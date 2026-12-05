# Units and the `.unit` file format

## The structure

A **Unit** holds a sequence of **cells** as a tree in which every inner node has exactly
five children and every leaf list holds five cells.

- `n` cells get the smallest **depth** `d ≥ 1` with `5**d ≥ n`; past the last cell the tree
  is padded with empty cells (`None`) to exactly `5**d` cells.
- Every cell has a **path**: `d` digits `0–4`, outermost first. The path of cell `i` is
  `i` written in base 5 with `d` digits, so `Unit.path_at(7, 2) == (1, 2)`.
- A path of length `k < d` names a **branch** holding `5**(d-k)` consecutive cells:
  `Unit.span(path) == (start, size)`.
- Nearby cells share branches: the 125 words of a depth-3 branch are contiguous text.

| depth | cells | example |
|---|---|---|
| 1 | 5 | a short phrase |
| 3 | 125 | a paragraph |
| 6 | 15 625 | a short story, or a 125 × 125 picture |
| 12 | 244 140 625 | all of Simple English Wikipedia (296 M characters ≈ 109 M word cells) |

Units are immutable; every operation returns a new Unit.

## Cells

A leaf cell holds one value (`unikoodi.cells`):

| kind | Python value | example |
|---|---|---|
| word | non-empty `str` | `"hello"`, `" "`, `","`, `"\n\n"` |
| int | `int`, any size | `42`, `-7`, `10**30` |
| bool | `bool` | `True` |
| colour | `Colour(r, g, b[, a])`, 0–255 each | `Colour.parse("#ff8800")` |
| unorm | `float` in 0.0 … 1.0 | `0.25` |
| empty | `None` | padding, or a gap |

Kinds never mix: `1`, `True` and `1.0` are three different cells, for equality, hashing,
`diff` and digests alike. A string is always a word; `"#ff8800"` is a word,
`Colour.parse("#ff8800")` a colour.

**Text becomes words.** `Unit(text)` splits text into runs of letters and digits, runs of
whitespace, and single punctuation marks or symbols (the regular expression
`\w+|\s+|[^\w\s]`), so `"".join(Unit(text).cells) == text` for every text and `u.text`
gives it back. `Unit.from_values(values)` takes cells directly; `Unit.from_chars(text)`
makes one cell per character (grids, chess boards, pictures spelled as text).

`u.text` joins a Unit's word cells and leaves the other kinds out.

## Pictures

Two ways, both with interleaved row and column digits in each path,
`(y1, x1, y2, x2, …)`, so every two levels split an area of the picture into a 5 × 5 grid:

- **Fitted, lossy** (`Unit.from_image`, `unikoodi.image`): the picture is letterboxed into
  `5**m × 5**m` pixels and each pixel is one `Colour` cell from a mode's palette (`rgb64`
  dithered, `rgb4096`, `gray256`). `image.to_characters` spells it one character per pixel
  for models that read text.
- **Exact, any size** (`Unit.from_picture`, `unikoodi.picture`): every pixel comes back.
  Cells are 5 × 5 pixel *tiles* on a `5**t` grid: a `Colour` for a flat tile, an `int`
  holding the tile's entropy-coded pixels otherwise, `None` outside the picture. Branch 0
  holds the header cells `"picture", "upc", 1, width, height, mode`. The codec is described
  in the module's docstring.

## The `.unit` file

```
UNIT/2 {"format": 2, "length": 61234, "depth": 7, "body": "text", "chars": 295807, "sha256": "…", "extra": {…}}␠␠␠…␤
<the body>
```

- **Header:** exactly 4096 bytes: the magic `UNIT/2 `, one JSON object, spaces, and a
  final newline. `length` counts cells, `depth` follows from it, `sha256` is over the body.
- **`extra`:** free metadata (source, title, language, era, emotion colour, …). Because
  the header has a fixed size it can be rewritten in place: `Unit.annotate(path, key=value)`.
- **Body `"text"`:** UTF-8 text whose words are exactly the cells — any Unit for which
  `u.is_text()` holds. It is plain text, so it streams without loading
  (`unikoodi.corpus.iter_chunks`); `chars` is its length in characters.
- **Body `"cells"`:** every other Unit, as `unikoodi.cells.pack` bytes: a tag byte per cell,
  then its payload (LEB128 lengths, zigzag varints for ints, 3 or 4 colour bytes, an
  8-byte double for unorms). A run of empty cells, or of a repeated cell, is one tag and a
  count. Trailing empty cells are padding and are not stored.

`Unit.save` picks the body; `UnitWriter(path)` streams text and `UnitWriter(path,
cells=True)` streams cells. Readers can look at the header alone (`Unit.peek`);
`Unit.load` verifies length and checksum.

**Format 1** files (magic `UNIT/1 `, one character per cell, typed values as Private Use
Area characters U+E000–U+E1FF) are still read: each character becomes one cell, and
`u.to_chars()` spells such a Unit back the same way. `unikoodi corpus upgrade <folder>`
converts them: a text body is already a format-2 text body, so only the header (now counting
words) and the index (`cell`, `cells`, `path`) are rewritten; files of typed cells get a
cells body.

## Digested collections

A collection of documents (articles, books, stories) is one `.unit` file with a text body —
or several shards of about 5¹² characters — plus an index next to it:

```
simplewiki.unit
simplewiki.index.jsonl     {"title": "Finland", "start": 865405, "length": 12852, "cell": 181220, "cells": 2701, "path": [0, 0, …]}
```

Documents are `Title\n\nbody` (or just the body), separated by `\n\n\n`. `start` and
`length` are character offsets into the text (for streaming); `cell` and `cells` locate the
document's words, and `path` is the Unit path of its first word at the file's final depth.
`unikoodi.corpus.iter_articles(path)` streams `(entry, text)` pairs in file order.
