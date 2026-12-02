"""Corpora as Units: cleaning, digesting, streaming and analysing.

    text       clean_text, clean_wikitext, book_text, repair_mojibake, openings
    writers    DocumentWriter, digest_documents (sharded, disk-guarded)
    sources    Wikipedia dumps, Gutenberg books, TinyStories, parquet datasets
    reading    iter_articles, iter_chunks, find_article (no full loads)
    analysis   corpus_stats, corpus_emotions, colour_units

Needs the [corpus] extra for Wikipedia (mwparserfromhell) and parquet (pyarrow), and
the [emotion] extra for the emotion analyses.
"""
from .reading import find_article, iter_articles, iter_chunks
from .text import book_text, clean_text, clean_wikitext, openings, repair_mojibake
from .writers import SEPARATOR, DocumentWriter, digest_documents

__all__ = ["DocumentWriter", "SEPARATOR", "book_text", "clean_text", "clean_wikitext", "digest_documents",
           "find_article", "iter_articles", "iter_chunks", "openings", "repair_mojibake"]
