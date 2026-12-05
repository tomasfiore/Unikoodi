"""Emotion -> colour model that reads Units.

    config    paths, labels, colours, window size
    data      emotion datasets, NRC colour lexicon, books
    model     word-cell vocabulary, Unit-path transformer, save/load
    train     pretraining, supervised training, REINFORCE, full run
    analyse   UnitColourer (trees per node and per layer) and renderers
"""
from .analyse import UnitColourer, render_html, render_text
from .config import COLOURS, EMOTIONS, LABELS

__all__ = ["UnitColourer", "render_html", "render_text", "COLOURS", "EMOTIONS", "LABELS"]
