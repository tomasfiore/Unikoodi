"""Download Project Gutenberg books across languages and eras into library/books/world/.

    python scripts/download_world_books.py                 # default selection
    python scripts/download_world_books.py --per-era 5     # more per language and era
    python scripts/download_world_books.py --plan-only     # show the selection, download nothing

Selection (from the catalogue's language and author birth/death years):
  copyright  by default only books whose every author and translator died more than 70 years
             ago (free in life+70 countries too); --copyright any adds US-only public domain
  eras       ancient (< 500), medieval (500-1500), early modern (1500-1800),
             19th century (1800-1900), 20th century (1900-), unknown
  per era    up to --per-era books for each language, literature first (fiction, poetry,
             drama, philosophy, mythology), then Gutenberg's earliest entries in that language
  rare       languages with at most --rare-limit texts are taken whole

Files: library/books/world/<language>/<id>.txt plus manifest.json (id, title, authors,
language, era, year). Resumable: rerun to fetch what is missing. Uses the pglaf mirror,
two downloads at a time.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from unikoodi import paths
from unikoodi.licences import book_copyright

OUT = paths.data_dir() / "books" / "world"
CATALOG = OUT / "pg_catalog.csv"
MIRROR = "https://gutenberg.pglaf.org"
ERAS = [("ancient", -10000, 500), ("medieval", 500, 1500), ("early modern", 1500, 1800),
        ("19th century", 1800, 1900), ("20th century", 1900, 3000)]
LITERARY = re.compile(r"fiction|poetry|poems|drama|plays|literature|novel|classics|philosophy|"
                      r"mytholog|fairy|tales|legends|epic", re.I)
YEAR = re.compile(r"(\d{1,4})\??\s*(BCE|B\.?C\.?)?")


def author_year(authors: str):
    """A representative year for the first author: birth year, else death year (BCE negative)."""
    first = authors.split(";")[0]
    century = re.search(r"(\d{1,2})(?:st|nd|rd|th) century\s*(BCE|B\.?C\.?)?", first)
    if century:  # "active 13th century" -> 1250
        year = (int(century.group(1)) - 1) * 100 + 50
        return -year if century.group(2) else year
    for m in YEAR.finditer(first):
        if not re.search(r"\d", m.group(0)):
            continue
        year = int(m.group(1))
        return -year if m.group(2) else year
    return None


def era_of(year) -> str:
    if year is None:
        return "unknown"
    return next(name for name, lo, hi in ERAS if lo <= year < hi)


def plan(per_era: int, rare_limit: int, copyright: str = "public-domain") -> list:
    rows = [r for r in csv.DictReader(open(CATALOG, encoding="utf-8")) if r["Type"] == "Text"]
    by_lang = {}
    for r in rows:
        langs = [x.strip() for x in r["Language"].split(";") if x.strip()]
        if len(langs) != 1:  # bilingual editions and dictionaries muddle a language's sample
            continue
        by_lang.setdefault(langs[0], []).append(r)
    chosen = []
    for _lang, books in sorted(by_lang.items()):
        for r in books:
            r["_copyright"] = book_copyright(r["Authors"])
        if copyright == "public-domain":  # leave out what is still protected in life+70 countries
            books = [r for r in books if r["_copyright"] == "public domain"]
        if not books:
            continue
        for r in books:
            r["_year"] = author_year(r["Authors"])
            r["_era"] = era_of(r["_year"])
            r["_literary"] = bool(LITERARY.search(r["Subjects"] + " " + r["Bookshelves"]))
        if len(books) <= rare_limit:
            chosen += books
            continue
        for era in [e for e, _, _ in ERAS] + ["unknown"]:
            pool = [r for r in books if r["_era"] == era]
            pool.sort(key=lambda r: (not r["_literary"], int(r["Text#"])))
            take = per_era if era != "unknown" else max(1, per_era // 3)
            authors, picked = set(), []
            for r in pool:  # one book per author first, for variety
                author = r["Authors"].split(";")[0].split(",")[0].strip()
                if author not in authors:
                    authors.add(author)
                    picked.append(r)
                if len(picked) == take:
                    break
            chosen += picked
    return chosen


def fetch(r) -> tuple:
    lang = r["Language"].strip()
    dest = OUT / lang / f"{r['Text#']}.txt"
    if dest.exists() and dest.stat().st_size > 0:
        return r, "have"
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"{MIRROR}/cache/epub/{r['Text#']}/pg{r['Text#']}.txt"
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "unit-library-downloader"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = resp.read()
            tmp = dest.with_suffix(".tmp")
            tmp.write_bytes(data)
            tmp.replace(dest)
            time.sleep(1)  # be gentle with the mirror
            return r, "ok"
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return r, "no plain-text edition"
            time.sleep(10 * (attempt + 1))
        except Exception:
            time.sleep(10 * (attempt + 1))
    return r, "failed"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-era", type=int, default=3)
    ap.add_argument("--rare-limit", type=int, default=8)
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--copyright", choices=["public-domain", "any"], default="public-domain",
                    help="public-domain (default): only books whose authors and translators all died more "
                         "than 70 years ago; any: also books that are public domain in the US only")
    args = ap.parse_args()
    if not CATALOG.exists():
        OUT.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(f"{MIRROR}/cache/epub/feeds/pg_catalog.csv", CATALOG)
    chosen = plan(args.per_era, args.rare_limit, args.copyright)
    langs = sorted({r["Language"] for r in chosen})
    print(f"{len(chosen)} books in {len(langs)} languages")
    for era in [e for e, _, _ in ERAS] + ["unknown"]:
        print(f"  {era:<13} {sum(r['_era'] == era for r in chosen):>4}")
    if args.plan_only:
        for r in chosen:
            print(f"{r['Language']:<4} {r['_era']:<13} {r['_year'] or '':>6}  {r['Title'][:60]!r}  {r['Authors'][:40]}")
        return
    manifest, done = [], 0
    with ThreadPoolExecutor(2) as pool:
        for r, status in pool.map(fetch, chosen):
            done += 1
            if status in ("ok", "have"):
                manifest.append({"id": int(r["Text#"]), "title": r["Title"], "authors": r["Authors"],
                                 "language": r["Language"].strip(), "era": r["_era"], "year": r["_year"],
                                 "file": f"{r['Language'].strip()}/{r['Text#']}.txt",
                                 "copyright": r["_copyright"]})
            if status not in ("have",):
                print(f"[{done}/{len(chosen)}] {status:<22} {r['Language']:<4} {r['Title'][:60]}", flush=True)
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"done: {len(manifest)} books in {len({m['language'] for m in manifest})} languages -> {OUT}")


if __name__ == "__main__":
    sys.exit(main())
