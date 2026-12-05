"""Faces with an expression label, read by the model as picture Units.

A face is a 125 x 125 grey picture Unit (depth 6): its paths interleave row and column digits,
(y1, x1, y2, x2, y3, x3), like every picture Unit. The model reads a Unit one depth-3 branch of
125 cells at a time; for a picture each of its 125 depth-3 branches is one input token, the
125 grey values under it (a strip 5 pixels high and 25 wide), and the token's position is its
path, just as a word's is. So text and faces go through the same transformer and heads.

Datasets (all research-only; see unikoodi.licences):
    fer2013     library/emotion/faces/fer2013/{train,test}.parquet (scripts/download_emotion_data.py)
    affectnet   library/emotion/faces/affectnet/<split>/<label>/*.jpg|png, once you have it
    rafdb       library/emotion/faces/rafdb/<split>/<label>/*.jpg|png, once you have it

Folder labels may be names (angry, happy, ...) or the dataset's own numbers.
"""
from __future__ import annotations

import io

import numpy as np

from .config import LABELS, LIB

SIDE = 125                 # a face is a depth-6 picture Unit
STORE = 48                 # faces are kept at 48 x 48 grey (FER2013's size) until a batch is made
FACES = LIB / "emotion" / "faces"
LEVELS = 3                 # base-5 digits per axis


def _unit_order() -> np.ndarray:
    """ORDER[y, x]: the picture-Unit cell index of pixel (x, y), digits interleaved."""
    v = np.arange(SIDE)
    y_part, x_part = np.zeros(SIDE, np.int64), np.zeros(SIDE, np.int64)
    for k in range(LEVELS):
        digit = (v // 5 ** (LEVELS - 1 - k)) % 5
        y_part += digit * 5 ** (2 * LEVELS - 1 - 2 * k)
        x_part += digit * 5 ** (2 * LEVELS - 2 - 2 * k)
    return y_part[:, None] + x_part[None, :]


ORDER = _unit_order()
_GATHER = np.argsort(ORDER.ravel())         # Unit order -> row-major pixel position

# Each dataset's label names onto the model's labels; expressions carry no anticipation or trust.
NAMES = {
    "angry": "anger", "anger": "anger", "disgust": "disgust", "disgusted": "disgust", "fear": "fear",
    "fearful": "fear", "happy": "joy", "happiness": "joy", "joy": "joy", "sad": "sadness",
    "sadness": "sadness", "surprise": "surprise", "surprised": "surprise", "neutral": "neutral",
}
NUMBERED = {   # datasets that name their label folders by number
    "affectnet": ["neutral", "happy", "sad", "surprise", "fear", "disgust", "anger", "contempt"],
    "rafdb": [None, "surprise", "fear", "disgust", "happiness", "sadness", "anger", "neutral"],
}
FACE_MASK = [0.0 if label in ("anticipation", "trust") else 1.0 for label in LABELS]


def tokens(faces: np.ndarray) -> np.ndarray:
    """[B, h, w] uint8 grey faces -> [B, 125, 125] float tokens in 0..1: each face resized to
    125 x 125, its pixels put in picture-Unit order, one row per depth-3 branch."""
    import torch
    import torch.nn.functional as F
    x = torch.as_tensor(np.ascontiguousarray(faces), dtype=torch.float32).unsqueeze(1) / 255
    if x.shape[-1] != SIDE or x.shape[-2] != SIDE:
        x = F.interpolate(x, size=(SIDE, SIDE), mode="bilinear", align_corners=False)
    flat = x.reshape(len(x), SIDE * SIDE)[:, _GATHER]
    return flat.reshape(len(x), SIDE, SIDE)


def augment(faces: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Training variety: mirror half the faces, shift each up to 3 pixels, vary contrast."""
    out = faces.copy()
    flip = rng.random(len(out)) < 0.5
    out[flip] = out[flip, :, ::-1]
    padded = np.pad(out, ((0, 0), (3, 3), (3, 3)), mode="edge")
    for i in range(len(out)):
        dy, dx = rng.integers(0, 7, 2)
        out[i] = padded[i, dy:dy + out.shape[1], dx:dx + out.shape[2]]
    gain = rng.uniform(0.8, 1.2, (len(out), 1, 1))
    bias = rng.uniform(-20, 20, (len(out), 1, 1))
    return np.clip(out * gain + bias, 0, 255).astype(np.uint8)


def picture_tokens(unit) -> np.ndarray:
    """A grey picture Unit (Unit.from_image(..., side=125, mode="gray256")) as the model's
    [125, 125] tokens: its cells are already in Unit order."""
    cells = np.array([(c.r + c.g + c.b) / 3 if c is not None else 0 for c in unit.cells], np.float32)
    cells = np.pad(cells, (0, SIDE * SIDE - len(cells)))
    return cells.reshape(SIDE, SIDE) / 255


def _grey(data: bytes) -> np.ndarray:
    from PIL import Image
    with Image.open(io.BytesIO(data)) as im:
        return np.asarray(im.convert("L").resize((STORE, STORE), Image.BILINEAR), np.uint8)


def _labels(name: str) -> list:
    from .data import labels_vector
    return labels_vector([NAMES[name]])


def load_fer2013() -> tuple:
    """(train, val) rows (face, y, src, mask) from the FER2013 parquet files."""
    import pyarrow.parquet as pq
    base = FACES / "fer2013"
    if not (base / "train.parquet").exists():
        return [], []
    names = (base / "classnames.txt").read_text().split()
    out = []
    for split in ("train", "test"):
        rows = []
        for r in pq.read_table(base / f"{split}.parquet", columns=["cls", "jpg"]).to_pylist():
            rows.append((_grey(r["jpg"]["bytes"]), _labels(names[r["cls"]]), "fer2013", FACE_MASK))
        out.append(rows)
    return out[0], out[1]


def load_folder(name: str) -> tuple:
    """(train, val) rows from library/emotion/faces/<name>/<split>/<label>/ (AffectNet, RAF-DB).
    A split folder whose name starts with "val" or "test" is validation; labels the model
    has no emotion for (contempt) are skipped."""
    base = FACES / name
    if not base.exists():
        return [], []
    train, val = [], []
    for split in sorted(p for p in base.iterdir() if p.is_dir()):
        dest = val if split.name.lower().startswith(("val", "test")) else train
        for folder in sorted(p for p in split.iterdir() if p.is_dir()):
            label = folder.name.lower()
            if label.isdigit() and name in NUMBERED:
                index = int(label)
                label = NUMBERED[name][index] if index < len(NUMBERED[name]) else None
            if label not in NAMES:
                continue
            for f in sorted(folder.iterdir()):
                if f.suffix.lower() in (".jpg", ".jpeg", ".png"):
                    dest.append((_grey(f.read_bytes()), _labels(label), name, FACE_MASK))
    return train, val


def load_faces(sources) -> tuple:
    """(train, val) face rows for the named sources that are present."""
    train, val = [], []
    for source in sources:
        if source == "fer2013":
            t, v = load_fer2013()
        elif source in ("affectnet", "rafdb"):
            t, v = load_folder(source)
        else:
            continue
        train += t
        val += v
    return train, val


def present(name: str) -> bool:
    return (FACES / name).exists() and any((FACES / name).iterdir())
