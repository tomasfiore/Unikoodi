"""Download the emotion datasets beyond the core set (scripts/download_library.sh has that).

    python scripts/download_emotion_data.py            # everything below, into library/emotion/
    python scripts/download_emotion_data.py brighter fer2013

Commercially usable:
    brighter          BRIGHTER, all 28 languages (CC BY 4.0)
Research only (non-commercial or unclear terms; used by `--licence research` training):
    tweet_eval        TweetEval emotion: SemEval-2018 tweets (anger, joy, optimism, sadness)
    empathetic        EmpatheticDialogues: situations written for 32 emotions (CC BY-NC 4.0)
    daily_dialog      DailyDialog: utterances with 7 emotion labels (CC BY-NC-SA 4.0)
    meld              MELD: Friends dialogue lines with 7 emotions (GPL-3.0; the text only)
    fer2013           FER2013: 35 887 48x48 grey faces, 7 expressions (ICML 2013 challenge)

AffectNet and RAF-DB are only given out on request: put them, once you have them, under
library/emotion/faces/affectnet/ or .../rafdb/ as one folder per label (see unikoodi.emotion.faces).
Every file is fetched once; existing files are kept.
"""
from __future__ import annotations

import sys
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
E = ROOT / "library" / "emotion"
HF = "https://huggingface.co"
BRIGHTER_LANGS = ["afr", "arq", "ary", "chn", "deu", "eng", "esp", "hau", "hin", "ibo", "ind", "jav", "kin",
                  "mar", "pcm", "ptbr", "ptmz", "ron", "rus", "sun", "swa", "swe", "tat", "ukr", "vmw", "xho",
                  "yor", "zul"]


def get(url: str, dest: Path, tries: int = 4) -> Path:
    """Fetch url to dest (via a temporary file), unless dest exists."""
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "unikoodi-downloader"})
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            tmp.replace(dest)
            print(f"  {dest.relative_to(ROOT)}  {dest.stat().st_size / 1e6:.1f} MB", flush=True)
            time.sleep(0.5)                       # be gentle with the hosts
            return dest
        except OSError as e:
            print(f"  retry {attempt + 1} {url}: {e}", flush=True)
            time.sleep(5 * (attempt + 1))
    raise OSError(f"could not fetch {url}")


def brighter():
    base = f"{HF}/datasets/brighter-dataset/BRIGHTER-emotion-categories/resolve/main"
    get(f"{base}/README.md", E / "brighter" / "README.md")
    for lang in BRIGHTER_LANGS:
        for split in ("train", "dev", "test"):
            try:
                get(f"{base}/{lang}/{split}-00000-of-00001.parquet", E / "brighter" / lang / f"{split}.parquet")
            except OSError as e:                  # not every language has every split
                print(f"  (skipped) {e}")


def tweet_eval():
    for split in ("train", "validation", "test"):
        get(f"{HF}/api/datasets/cardiffnlp/tweet_eval/parquet/emotion/{split}/0.parquet",
            E / "tweet_eval" / f"{split}.parquet")


def _unpack(archive: Path, dest: Path):
    marker = dest / ".unpacked"
    if marker.exists():
        return
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as z:
            for member in z.namelist():           # stay inside dest
                if member.startswith("/") or ".." in Path(member).parts:
                    raise ValueError(f"unsafe path in {archive}: {member}")
            z.extractall(dest)
    else:
        with tarfile.open(archive) as t:
            t.extractall(dest, filter="data")
    marker.touch()


def empathetic():
    archive = get("https://dl.fbaipublicfiles.com/parlai/empatheticdialogues/empatheticdialogues.tar.gz",
                  E / "empathetic_dialogues" / "empatheticdialogues.tar.gz")
    _unpack(archive, E / "empathetic_dialogues")


def daily_dialog():
    # The original host (yanran.li) is gone; this mirror keeps the original split archives
    # (CC BY-NC-SA allows sharing them).
    base = f"{HF}/datasets/roskoN/dailydialog/resolve/main"
    for split in ("train", "validation", "test"):
        archive = get(f"{base}/{split}.zip", E / "daily_dialog" / f"{split}.zip")
        _unpack(archive, E / "daily_dialog" / split)


def meld():
    base = "https://raw.githubusercontent.com/declare-lab/MELD/master"
    for split in ("train", "dev", "test"):
        get(f"{base}/data/MELD/{split}_sent_emo.csv", E / "meld" / f"{split}_sent_emo.csv")
    get(f"{base}/LICENSE", E / "meld" / "LICENSE")


def fer2013():
    base = f"{HF}/api/datasets/clip-benchmark/wds_fer2013/parquet/default"
    for split in ("train", "test"):
        get(f"{base}/{split}/0.parquet", E / "faces" / "fer2013" / f"{split}.parquet")
    get(f"{HF}/datasets/clip-benchmark/wds_fer2013/raw/main/classnames.txt",
        E / "faces" / "fer2013" / "classnames.txt")


SETS = {"brighter": brighter, "tweet_eval": tweet_eval, "empathetic": empathetic,
        "daily_dialog": daily_dialog, "meld": meld, "fer2013": fer2013}


def main(argv=None):
    names = (argv if argv is not None else sys.argv[1:]) or list(SETS)
    for name in names:
        if name not in SETS:
            sys.exit(f"unknown set {name!r}; choose from {', '.join(SETS)}")
        print(f"== {name}", flush=True)
        SETS[name]()


if __name__ == "__main__":
    main()
