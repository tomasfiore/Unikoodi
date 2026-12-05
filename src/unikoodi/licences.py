"""The licences of the outside data unikoodi can use, and what they allow.

unikoodi's code is MIT-licensed and ships no data. The data its scripts download and its
models train on keep their own licences; this registry records them so training can stay
commercially usable by default and say exactly what a model was built from.

    commercial=True    usable in commercial products (with the listed attribution/conditions)
    commercial=False   research / non-commercial only
    commercial=None    unclear; avoided for commercial models

This is a record of the sources' stated terms, not legal advice.
"""
from __future__ import annotations

import datetime
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Source:
    name: str
    licence: str
    commercial: bool | None
    attribution: str
    url: str
    conditions: str = ""


SOURCES = {
    "goemotions": Source(
        "GoEmotions", "Apache-2.0", True,
        "Demszky et al. (2020), GoEmotions: A Dataset of Fine-Grained Emotions. Google Research.",
        "https://github.com/google-research/google-research/tree/master/goemotions",
        "keep the Apache 2.0 licence notice"),
    "xed": Source(
        "XED", "CC-BY-4.0", True,
        "Öhman, Pàmies, Kajava, Tiedemann (2020), XED: A Multilingual Dataset for Sentiment "
        "Analysis and Emotion Detection. COLING 2020.",
        "https://github.com/Helsinki-NLP/XED", "attribution"),
    "brighter": Source(
        "BRIGHTER (SemEval-2025 Task 11), 28 languages", "CC-BY-4.0", True,
        "Muhammad et al. (2025), BRIGHTER: BRIdging the Gap in Human-Annotated Textual Emotion "
        "Recognition Datasets for 28 Languages. ACL 2025.",
        "https://huggingface.co/datasets/brighter-dataset/BRIGHTER-emotion-categories", "attribution"),
    "gutenberg": Source(
        "Project Gutenberg (public-domain texts)", "Public domain (US)", True,
        "Texts from Project Gutenberg, https://www.gutenberg.org",
        "https://www.gutenberg.org",
        "outside the US, every author and translator must have died > 70 years ago; files marked "
        "'COPYRIGHTED Project Gutenberg eBook' are excluded"),
    "wikipedia": Source(
        "Wikipedia", "CC-BY-SA-4.0", True,
        "Text from Wikipedia (Simple English and Finnish editions), CC BY-SA 4.0.",
        "https://dumps.wikimedia.org",
        "redistributing the text (e.g. digested Units) requires attribution and CC BY-SA"),
    "fineweb-edu": Source(
        "FineWeb-Edu", "ODC-By-1.0", True,
        "Penedo et al. (2024), FineWeb-Edu. Hugging Face.",
        "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu",
        "attribution; also subject to CommonCrawl's terms of use"),
    "tinystories": Source(
        "TinyStories", "CDLA-Sharing-1.0", True,
        "Eldan & Li (2023), TinyStories.", "https://huggingface.co/datasets/roneneldan/TinyStories",
        "shared copies of the data keep CDLA-Sharing-1.0"),
    "openwebtext": Source(
        "OpenWebText", "CC0 (collection); contents copyrighted by their authors", None,
        "Gokaslan & Cohen (2019), OpenWebText Corpus.",
        "https://huggingface.co/datasets/Skylion007/openwebtext",
        "the web pages themselves are not openly licensed"),
    "lichess-puzzles": Source(
        "Lichess puzzle database", "CC0-1.0", True,
        "Lichess.org open database: puzzles generated from rated games.",
        "https://database.lichess.org/#puzzles"),
    "pgnmentor": Source(
        "PGN Mentor game collections", "free of charge; no licence stated", None,
        "Game collections of famous players, pgnmentor.com.",
        "https://www.pgnmentor.com/files.html",
        "game moves are facts, but the collections are someone's compilation: not used for "
        "commercial training"),
    "full-morphy": Source(
        "The Full Morphy (Tim Krabbé, Jack Goossens)", "free download; no licence stated", None,
        "All 415 surviving games of Paul Morphy, after Maroczy (1909) and Sergeant (1916, 1930).",
        "https://timkr.home.xs4all.nl/ChessTutor/morphy.htm",
        "the games are from 1846-1869; the collection carries no licence: not used for commercial training"),
    "wikimedia-pictures": Source(
        "Paintings and film stills from Wikimedia Commons", "per file: public domain, CC0, CC BY or CC BY-SA",
        True, "Each picture's author and licence as Wikimedia Commons states them "
        "(library/pictures/manifest.json).",
        "https://commons.wikimedia.org",
        "only freely licensed files are downloaded; CC BY / CC BY-SA files need their author credited "
        "(and BY-SA the same licence when shared)"),
    "tweet-eval": Source(
        "TweetEval emotion (SemEval-2018 Affect in Tweets)", "unknown; tweets under Twitter/X terms", None,
        "Barbieri et al. (2020), TweetEval; Mohammad et al. (2018), SemEval-2018 Task 1.",
        "https://huggingface.co/datasets/cardiffnlp/tweet_eval",
        "tweet texts belong to their authors: research use only"),
    "empathetic-dialogues": Source(
        "EmpatheticDialogues", "CC-BY-NC-4.0", False,
        "Rashkin et al. (2019), Towards Empathetic Open-domain Conversation Models. ACL 2019.",
        "https://github.com/facebookresearch/EmpatheticDialogues"),
    "daily-dialog": Source(
        "DailyDialog", "CC-BY-NC-SA-4.0", False,
        "Li et al. (2017), DailyDialog: A Manually Labelled Multi-turn Dialogue Dataset. IJCNLP 2017.",
        "http://yanran.li/dailydialog"),
    "meld": Source(
        "MELD (text of the dialogue lines)", "GPL-3.0 (annotations); lines from the TV series Friends", None,
        "Poria et al. (2019), MELD: A Multimodal Multi-Party Dataset for Emotion Recognition in "
        "Conversations. ACL 2019.",
        "https://github.com/declare-lab/MELD",
        "the dialogue itself is from a copyrighted TV series: research use only"),
    "fer2013": Source(
        "FER2013 facial expressions", "no licence stated; faces gathered from web image search", None,
        "Goodfellow et al. (2013), Challenges in Representation Learning: A report on three machine "
        "learning contests (ICML 2013 workshop).",
        "https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge",
        "pictures of real people from the web: research use only, never redistributed"),
    "affectnet": Source(
        "AffectNet", "academic research only, by agreement with the authors", False,
        "Mollahosseini, Hasani, Mahoor (2017), AffectNet: A Database for Facial Expression, Valence, "
        "and Arousal Computing in the Wild.",
        "http://mohammadmahoor.com/affectnet/", "only with your own signed agreement"),
    "rafdb": Source(
        "RAF-DB (basic emotions)", "non-commercial research only, by agreement with the authors", False,
        "Li, Deng, Du (2017), Reliable Crowdsourcing and Deep Locality-Preserving Learning for "
        "Expression Recognition in the Wild. CVPR 2017.",
        "http://www.whdeng.cn/raf/model1.html", "only with your own signed agreement"),
    "dair-emotion": Source(
        "dair-ai/emotion", "educational and research purposes only", False,
        "Saravia et al. (2018), CARER: Contextualized Affect Representations for Emotion Recognition.",
        "https://huggingface.co/datasets/dair-ai/emotion"),
    "nrc-colour": Source(
        "NRC Word-Colour Association Lexicon", "non-commercial research (commercial licence from NRC)", False,
        "Mohammad (2011), Colourful Language: Measuring Word-Colour Associations.",
        "https://saifmohammad.com/WebPages/lexicons.html"),
    "nrc-emotion": Source(
        "NRC Emotion Lexicon (incl. translations)", "non-commercial research (commercial licence from NRC)",
        False, "Mohammad & Turney (2013), Crowdsourcing a Word-Emotion Association Lexicon.",
        "https://saifmohammad.com/WebPages/lexicons.html"),
}


def commercial_use(names) -> bool:
    """True only if every named source allows commercial use."""
    return all(SOURCES[n].commercial is True for n in names)


def describe(names) -> list:
    """Licence records for a list of source names (for checkpoints and reports)."""
    return [{"source": n, "licence": SOURCES[n].licence, "commercial": SOURCES[n].commercial}
            for n in names]


# --- copyright of individual books -------------------------------------------

LIFE_PLUS = 70
COPYRIGHTED_EBOOK = re.compile(r"This is a COPYRIGHTED Project Gutenberg eBook", re.I)
_PERSON_YEARS = re.compile(r"(\d{3,4})\??\s*(?:BCE|B\.?C\.?)?\s*-\s*(\d{3,4})?\??\s*(BCE|B\.?C\.?)?")


def book_copyright(authors: str | None, header_text: str = "", year: int | None = None) -> str:
    """Copyright status of a Gutenberg book from its catalogue "Authors" field and file header.

        "public domain"   every listed person (authors, translators, editors) died more than
                          70 years ago, so the text is free in life+70 countries too
        "us only"         public domain in the US, but someone involved died too recently or
                          has no recorded death year
        "copyrighted"     the file says it is a COPYRIGHTED Project Gutenberg eBook
    """
    if COPYRIGHTED_EBOOK.search(header_text or ""):
        return "copyrighted"
    if not authors:
        return "us only"
    year = year or datetime.date.today().year
    for person in authors.split(";"):
        if "BCE" in person or "B.C" in person or "century" in person:
            continue  # ancient: long out of copyright
        m = _PERSON_YEARS.search(person)
        if not m or not m.group(2):
            return "us only"  # living, or no death year recorded
        if int(m.group(2)) > year - LIFE_PLUS - 1:
            return "us only"
    return "public domain"
