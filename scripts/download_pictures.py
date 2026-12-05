"""Download famous paintings and film stills from Wikimedia into library/pictures/.

    python scripts/download_pictures.py                  # everything below
    python scripts/download_pictures.py --stills 6       # more stills per film
    python scripts/download_pictures.py --width 2048     # larger images (default 1280 px wide)
    python scripts/download_pictures.py --plan-only      # list what would be fetched

Only freely licensed files are kept: paintings are old enough to be in the public domain
(the lead image of each painting's English Wikipedia article), and film stills come from
public-domain films (silent era, lapsed US copyright) found by Wikimedia Commons search.
Each file's licence, as Commons states it, is checked and recorded; anything not public
domain or CC0/CC BY/CC BY-SA is skipped.

Files: library/pictures/paintings/<slug>.jpg, library/pictures/films/<film>/<n>.jpg (or .png,
.gif, as the bytes are), and
manifest.json (title, artist/film, source page, licence, attribution). Resumable: rerun to
fetch what is missing. Requests are paced and honour Retry-After, as Wikimedia asks.

Turn one into a Unit with Unit.from_image(path, side=125).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

from unikoodi import paths

OUT = paths.data_dir() / "pictures"
UA = "unikoodi-picture-downloader/0.1 (research script; https://www.mediawiki.org/wiki/API:Etiquette)"
WIKI_API = "https://en.wikipedia.org/w/api.php"
COMMONS_API = "https://commons.wikimedia.org/w/api.php"
PAUSE = 1.5  # seconds between requests

# English Wikipedia article titles; the article's lead image is the painting.
PAINTINGS = [
    "Mona Lisa", "The Starry Night", "The Birth of Venus", "The Last Supper (Leonardo)",
    "Girl with a Pearl Earring", "The Night Watch", "The Great Wave off Kanagawa",
    "The Garden of Earthly Delights", "Las Meninas", "The Creation of Adam",
    "The Arnolfini Portrait", "The Kiss (Klimt)", "Wanderer above the Sea of Fog",
    "The Hay Wain", "Liberty Leading the People", "The Raft of the Medusa",
    "The Third of May 1808", "Impression, Sunrise", "A Sunday Afternoon on the Island of La Grande Jatte",
    "Bal du moulin de la Galette", "Luncheon of the Boating Party", "The Hunters in the Snow",
    "The Tower of Babel (Bruegel)", "The School of Athens", "Primavera (Botticelli)",
    "The Fighting Temeraire", "Rain, Steam and Speed – The Great Western Railway",
    "The Sleeping Gypsy", "Sunflowers (Van Gogh series)", "Café Terrace at Night",
    "The Night Café", "Bedroom in Arles", "Wheatfield with Crows", "Water Lilies (Monet series)",
    "Olympia (Manet)", "Le Déjeuner sur l'herbe", "A Bar at the Folies-Bergère",
    "The Gleaners", "The Angelus (painting)", "Whistler's Mother", "The Scream",
    "Nighthawks (painting)", "The Swing (Fragonard)", "Saturn Devouring His Son",
    "The Ambassadors (Holbein)", "Judith Slaying Holofernes (Artemisia Gentileschi, Naples)",
    "The Calling of Saint Matthew", "The Death of Marat", "Ivan the Terrible and His Son Ivan",
    "The Ninth Wave", "Barge Haulers on the Volga", "The Lady of Shalott (painting)",
    "Ophelia (painting)", "The Card Players", "Mont Sainte-Victoire (Cézanne)",
    "The Dance (Matisse)", "Composition VII", "Self-Portrait with Bandaged Ear",
    "The Persistence of Memory", "American Gothic", "Sunrise by the Ocean (Vasilyev)",
    "Symphony in White, No. 1: The White Girl", "The Boyhood of Raleigh",
    "Fifty-three Stations of the Tōkaidō", "Fine Wind, Clear Morning",
    "Along the River During the Qingming Festival", "The Wounded Angel",
    "The Death of Socrates", "Christina's World",
]

# Paintings whose article image is a scan too large for Commons to make thumbnails of
PAINTING_FILES = {"The Starry Night": "File:VanGogh-starry night ballance1.jpg"}

# Public-domain films (US): (folder, Commons search terms).
FILMS = [
    ("a-trip-to-the-moon-1902", "Le Voyage dans la Lune Méliès"),
    ("the-great-train-robbery-1903", "Great Train Robbery 1903"),
    ("the-cabinet-of-dr-caligari-1920", "Cabinet des Dr. Caligari"),
    ("the-kid-1921", "The Kid 1921 Chaplin"),
    ("nosferatu-1922", "Nosferatu 1922"),
    ("safety-last-1923", "Safety Last Harold Lloyd"),
    ("sherlock-jr-1924", "Sherlock Jr. Keaton"),
    ("the-phantom-of-the-opera-1925", "Phantom of the Opera 1925 Chaney"),
    ("battleship-potemkin-1925", "Battleship Potemkin"),
    ("the-gold-rush-1925", "The Gold Rush 1925 Chaplin"),
    ("the-general-1926", "The General 1926 Keaton"),
    ("metropolis-1927", "Metropolis 1927 Lang"),
    ("the-passion-of-joan-of-arc-1928", "Passion de Jeanne d'Arc Falconetti"),
    ("steamboat-bill-jr-1928", "Steamboat Bill Jr Keaton"),
    ("his-girl-friday-1940", "His Girl Friday"),
    ("detour-1945", "Detour 1945 film"),
    ("charade-1963", "Charade 1963 film"),
    ("night-of-the-living-dead-1968", "Night of the Living Dead 1968"),
]
SKIP_FILE = re.compile(r"poster|plakat|lobby|logo|cover|pressbook|program|advert|\bad\b|newspaper|notice|title screen|"
                       r"\.svg|\.pdf|\.tif|\.webm|\.ogv|\.djvu", re.I)
# Categories of files that are about a film but are not a scene from it
NOT_A_SCENE = re.compile(r"poster|advertis|pressbook|program|lobby card|magazine|newspaper|print media|"
                         r"church|organ|buildings|drawings|title cards|motion picture news", re.I)
SCENE = re.compile(r"screenshot|still|scene|publicity|frame", re.I)
FREE = re.compile(r"public domain|^pd|cc0|cc[ -]by", re.I)


def api(url: str, **params) -> dict:
    params = {**params, "format": "json", "formatversion": "2"}
    return json.loads(fetch(url + "?" + urllib.parse.urlencode(params)))


def fetch(url: str, tries: int = 6) -> bytes:
    """GET with pacing; waits out 429/5xx responses (Retry-After or exponential)."""
    for attempt in range(tries):
        time.sleep(PAUSE)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}),
                                        timeout=180) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code != 429 and e.code < 500 or attempt == tries - 1:
                raise
            wait = int(e.headers.get("Retry-After") or 0) or 5 * 2 ** attempt
            print(f"  {e.code}, waiting {wait} s", file=sys.stderr)
            time.sleep(wait)
        except (TimeoutError, urllib.error.URLError) as e:
            if attempt == tries - 1:
                raise
            print(f"  {e}, retrying", file=sys.stderr)
            time.sleep(5 * 2 ** attempt)
    raise RuntimeError("unreachable")


def image_type(data: bytes) -> str:
    """The file extension for an image's bytes (Commons may serve PNG or GIF thumbnails)."""
    if data.startswith(b"\x89PNG"):
        return "png"
    if data.startswith(b"GIF8"):
        return "gif"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "webp"
    return "jpg"


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:80]


def chunks(items, n=50):
    for i in range(0, len(items), n):
        yield items[i:i + n]


def painting_files() -> dict:
    """article title -> Commons file title of its lead image."""
    out = {}
    for batch in chunks(PAINTINGS):
        data = api(WIKI_API, action="query", prop="pageimages", piprop="name", redirects=1,
                   titles="|".join(batch))
        back = {}  # follow normalisation and redirects back to our own titles
        for key in ("normalized", "redirects"):
            for m in data["query"].get(key, []):
                back[m["to"]] = back.get(m["from"], m["from"])
        for page in data["query"]["pages"]:
            if "pageimage" in page:
                out[back.get(page["title"], page["title"])] = "File:" + page["pageimage"]
    return {**out, **{t: f for t, f in PAINTING_FILES.items() if t in PAINTINGS}}


def film_files(terms: str, n: int) -> list:
    """Up to n stills of a film: Commons search results that are not posters, ads, programmes
    or unrelated photos (by title and category), screenshots and stills first."""
    data = api(COMMONS_API, action="query", list="search", srnamespace=6, srlimit=40,
               srsearch=f"{terms} filetype:bitmap")
    if "query" not in data:
        print(f"  search failed: {data.get('error', data)}", file=sys.stderr)
        return []
    titles = [r["title"] for r in data["query"]["search"] if not SKIP_FILE.search(r["title"])]
    if not titles:
        return []
    cats = api(COMMONS_API, action="query", prop="categories", clshow="!hidden", cllimit="max",
               titles="|".join(titles))
    about = {p["title"]: " ".join(c["title"] for c in p.get("categories", [])) for p in cats["query"]["pages"]}
    for m in cats["query"].get("normalized", []):
        about.setdefault(m["from"], about.get(m["to"], ""))
    scenes = [t for t in titles if not NOT_A_SCENE.search(about.get(t, ""))]
    scenes.sort(key=lambda t: not SCENE.search(t + " " + about.get(t, "")))   # stable: search order within
    return scenes[:n]


def image_info(files: list, width: int) -> dict:
    """file title -> {url, licence, artist, page} for files Commons knows."""
    out = {}
    for batch in chunks(files, 10):  # thumbnails are rendered on request: keep batches small
        data = api(COMMONS_API, action="query", prop="imageinfo", iiprop="url|extmetadata",
                   iiurlwidth=width, iiextmetadatafilter="LicenseShortName|Artist|ObjectName",
                   titles="|".join(batch))
        back = {m["to"]: m["from"] for m in data["query"].get("normalized", [])}
        for page in data["query"]["pages"]:
            if "imageinfo" not in page:
                continue
            ii = page["imageinfo"][0]
            meta = {k: re.sub(r"<[^>]+>", "", v["value"]).strip()
                    for k, v in ii.get("extmetadata", {}).items()}
            out[back.get(page["title"], page["title"])] = {
                "url": ii.get("thumburl") or ii["url"], "page": ii["descriptionurl"],
                "licence": meta.get("LicenseShortName", ""), "artist": meta.get("Artist", ""),
                "name": meta.get("ObjectName", "")}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stills", type=int, default=4, help="stills per film (default 4)")
    ap.add_argument("--width", type=int, default=1280, help="image width in pixels (default 1280)")
    ap.add_argument("--plan-only", action="store_true")
    args = ap.parse_args()

    print("Finding paintings …")
    wanted = [("paintings", slug(title), title, f)
              for title, f in painting_files().items()]
    missing = set(PAINTINGS) - {w[2] for w in wanted}
    if missing:
        print(f"  no lead image for: {', '.join(sorted(missing))}")
    for folder, terms in FILMS:
        print(f"Finding stills: {folder} …")
        for i, f in enumerate(film_files(terms, args.stills), 1):
            wanted.append((f"films/{folder}", str(i), folder, f))

    info = image_info(sorted({w[3] for w in wanted}), args.width)
    manifest_path = OUT / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    got = skipped = 0
    for folder, name, title, f in wanted:
        meta = info.get(f)
        if not meta:
            continue
        if not FREE.search(meta["licence"]):
            print(f"  skip (licence {meta['licence'] or 'unknown'}): {f}")
            skipped += 1
            continue
        stem = f"{folder}/{name}"
        if args.plan_only:
            print(f"  {stem:60} {meta['licence']:16} {f}")
            continue
        have = sorted((OUT / folder).glob(f"{name}.*"))
        if have and manifest.get(f"{folder}/{have[0].name}", {}).get("file", f) != f:
            for old in have:                       # a different file was chosen this time
                manifest.pop(f"{folder}/{old.name}", None)
                old.unlink()
            have = []
        if have:
            rel = f"{folder}/{have[0].name}"
        else:
            try:
                data = fetch(meta["url"])
            except urllib.error.HTTPError as e:
                # Commons cannot render thumbnails of some very large originals: ask for a smaller one
                small = re.sub(r"/\d+px-", "/960px-", meta["url"])  # a standard thumbnail width
                if small == meta["url"]:
                    print(f"  failed ({e.code}): {f}")
                    continue
                try:
                    data = fetch(small)
                except urllib.error.HTTPError as e2:
                    print(f"  failed ({e2.code}): {f}")
                    continue
            rel = f"{stem}.{image_type(data)}"
            (OUT / rel).parent.mkdir(parents=True, exist_ok=True)
            (OUT / rel).write_bytes(data)
            print(f"  {rel}")
        manifest[rel] = {"title": title, "file": f, "name": meta["name"], "page": meta["page"],
                         "licence": meta["licence"], "artist": meta["artist"]}
        got += 1
    # films that now have fewer stills: drop the leftovers
    kept = {f"{folder}/{name}" for folder, name, _, _ in wanted}
    for rel in [r for r in manifest if r.startswith("films/") and r.rsplit(".", 1)[0] not in kept]:
        if not args.plan_only:
            (OUT / rel).unlink(missing_ok=True)
            del manifest[rel]
    if not args.plan_only:
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
        print(f"{got} pictures in {OUT} ({skipped} skipped for licence)")


if __name__ == "__main__":
    main()
