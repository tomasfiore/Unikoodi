"""Text hygiene: Unicode normalisation, Wikipedia markup removal, Gutenberg books, repairs."""
from __future__ import annotations

import re
import unicodedata

_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u200b-\u200f\u2028\u2029\ufeff]")   # controls, invisible marks


def clean_text(text: str) -> str:
    """NFC-normalised text without control or zero-width characters, tidy whitespace."""
    text = unicodedata.normalize("NFC", text)
    text = _CONTROL.sub("", text.replace("\t", " ").replace("\r", ""))
    text = re.sub(r"[  ]{2,}", " ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


_NON_ARTICLE_LINK = re.compile(
    r"^\s*:?\s*(file|image|category|media|wikipedia|wp|help|template|portal|user|talk|"
    r"tiedosto|kuva|luokka|[a-z]{2,3}(-[a-z]+)?)\s*:", re.I)


_REF = re.compile(r"<ref[^>/]*/>|<ref[^>]*>.*?</ref>", re.S | re.I)


_DROP_TAGS = re.compile(r"<(gallery|math|timeline|score|syntaxhighlight|source|imagemap)[^>]*>.*?</\1>",
                        re.S | re.I)


_COMMENT = re.compile(r"<!--.*?-->", re.S)


_TABLE = re.compile(r"\{\|(?:(?!\{\|).)*?\|\}", re.S)  # innermost {| ... |}


_TAIL_SECTIONS = re.compile(
    r"^(references|external links|see also|notes|further reading|sources|other websites|"
    r"related pages|lähteet|aiheesta muualla|katso myös|kirjallisuutta|viitteet|huomautukset|"
    r"lisää luettavaa|lähdeteokset|aiheesta muualla)$", re.I | re.M)


_MARKUP_LINE = re.compile(r"^\s*[|!{}]|\{\{|\}\}|\[\[|\]\]")


_DISAMBIGUATION = re.compile(r"\{\{\s*(disambig|disambiguation|täsmennyssivu|täsmennys)\s*[|}]", re.I)


def clean_wikitext(markup: str) -> str:
    """Plain prose from wiki markup: no templates, references, tables, files or categories."""
    import mwparserfromhell

    markup = _COMMENT.sub("", markup)
    markup = _REF.sub("", markup)
    markup = _DROP_TAGS.sub("", markup)
    for _ in range(5):  # nested tables
        markup, n = _TABLE.subn("", markup)
        if not n:
            break
    code = mwparserfromhell.parse(markup)
    for link in code.filter_wikilinks(recursive=True):
        if _NON_ARTICLE_LINK.match(str(link.title)):
            try:
                code.remove(link)
            except ValueError:
                pass  # already removed with a parent
    for heading in code.filter_headings(recursive=False):
        title = heading.title.strip_code().strip()
        code.replace(heading, f"\n\n{title}\n\n")
    text = code.strip_code(normalize=True, collapse=True, keep_template_params=False)
    text = re.sub(r"^\s*[*#:;]+\s*", "", text, flags=re.M)  # list and indent markers
    text = re.sub(r"'{2,}", "", text)                        # leftover bold/italic quotes
    text = re.sub(r"\(\s*[,;]?\s*\)", "", text)              # brackets emptied by template removal
    # Safety net for malformed templates the parser could not take apart: lines that are
    # still markup (infobox parameters, stray braces, table rows) are dropped.
    text = "\n".join(line for line in text.split("\n") if not _MARKUP_LINE.search(line))
    text = clean_text(text)
    tail = _TAIL_SECTIONS.search(text)                       # drop reference/link sections at the end
    return text[:tail.start()].rstrip() if tail else text


_START = re.compile(r"^\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG.*$", re.M)


_END = re.compile(r"^\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG", re.M)


PROSE_LINE = 50  # wrapped prose fills its lines; verse and headings do not


def gutenberg_meta(raw: str) -> dict:
    head = raw[:_START.search(raw).start()] if _START.search(raw) else raw[:5000]
    meta = {}
    for key in ("Title", "Author", "Language"):
        m = re.search(rf"^{key}:\s*(.+)$", head, re.M)
        if m:
            meta[key.lower()] = m.group(1).strip()
    return meta


def book_text(raw: str) -> str:
    """The book's own text with paragraphs restored.

    Gutenberg hard-wraps lines at ~70 characters. A paragraph whose lines (except the
    last) are all long is wrapped prose and its lines are joined; anything else —
    verse, headings, letters, tables of contents — keeps its line breaks.
    """
    raw = raw.replace("\r\n", "\n").replace("\r", "\n")
    start, end = _START.search(raw), _END.search(raw)
    body = raw[start.end() if start else 0:end.start() if end else len(raw)]
    paragraphs = []
    for block in re.split(r"\n\s*\n", body):
        lines = [line.strip() for line in block.split("\n") if line.strip()]
        if not lines:
            continue
        prose = len(lines) > 1 and all(len(line) >= PROSE_LINE for line in lines[:-1])
        paragraphs.append(" ".join(lines) if prose else "\n".join(lines))
    text = "\n\n".join(paragraphs)
    text = re.sub(r"(?<![\w_])_([^_\n]+?)_(?![\w_])", r"\1", text)  # _italics_
    return clean_text(text)


# Legacy code pages for languages whose old e-texts were sometimes stored in them and later
# mis-converted (the text then shows up as Western European letters: "ôáí" for "των").
LEGACY = {"el": ("cp1253", "iso8859_7"), "ru": ("cp1251", "koi8_r"), "bg": ("cp1251",),
          "sr": ("cp1251",), "uk": ("cp1251", "koi8_u"), "he": ("cp1255", "iso8859_8"),
          "ar": ("cp1256",), "fa": ("cp1256",)}


def repair_mojibake(text: str, language: str) -> str:
    """Undo legacy-code-page text that was decoded as Latin-1/cp1252, when that is clearly the case."""
    letters = [c for c in text[:100000] if c.isalpha()]
    if language not in LEGACY or not letters:
        return text
    if sum("À" <= c <= "ÿ" for c in letters) / len(letters) < 0.5:
        return text
    best, best_score = text, 0.0
    for wrong in ("cp1252", "latin-1"):
        try:
            raw = text.encode(wrong)
        except UnicodeEncodeError:
            continue
        for codec in LEGACY[language]:
            candidate = raw.decode(codec, errors="replace")
            sample = [c for c in candidate[:100000] if c.isalpha()]
            score = sum(ord(c) > 0x36f for c in sample) / max(1, len(sample))  # share in non-Latin scripts
            if score > best_score:
                best, best_score = candidate, score
    return best if best_score > 0.5 else text


def openings(text: str, count: int, window: int) -> list:
    """Up to `count` paragraph openings of `window` characters, spread evenly through the text."""
    paras = [p.replace("\n", " ").strip() for p in text.split("\n\n")]
    paras = [p for p in paras if len(p) >= 40]  # skip headings and stray lines
    if not paras:
        return [text[:window]] if text else []
    step = max(1, len(paras) / count)
    return [paras[int(i * step)][:window] for i in range(min(count, len(paras)))]
