"""Paths, label sets, colours and sizes shared by the emotion -> colour model."""
from __future__ import annotations

from .. import paths
from ..unit import BRANCH

# Resolved once, when the package is imported (see unikoodi.paths for the environment
# variables); set UNIKOODI_MODEL_DIR so a test run never touches a real run's files.
LIB = paths.data_dir()
MODEL_DIR = paths.models_dir()
METRICS = MODEL_DIR / "metrics.jsonl"
LIVE = MODEL_DIR / "live.pt"
FINAL = MODEL_DIR / "emotion_color.pt"

WINDOW_DEPTH = 3
WINDOW = BRANCH ** WINDOW_DEPTH  # 125 words: the model reads one depth-3 branch at a time
SEGMENT = BRANCH ** 2            # training inputs are trimmed to whole 25-word branches

EMOTIONS = ["anger", "anticipation", "disgust", "fear", "joy", "sadness", "surprise", "trust"]
LABELS = EMOTIONS + ["neutral"]
NEUTRAL = LABELS.index("neutral")

# The model's 11 colour outputs: the colours of the NRC Word-Colour Association Lexicon.
COLOURS = {
    "white": "#FFFFFF", "black": "#000000", "red": "#E01E1E", "green": "#1E9E3C",
    "yellow": "#FFD700", "blue": "#1F4FD8", "brown": "#7B4A1E", "pink": "#FF8FB8",
    "purple": "#7A2E9E", "orange": "#FF8C00", "grey": "#808080",
}
COLOUR_NAMES = list(COLOURS)

# Which colour output stands for each emotion. "Commercial" training, which avoids the
# non-commercial NRC lexicons, takes its colour targets from the emotion labels through
# this table, so in such a model every output used here means one emotion.
EMOTION_SLOTS = {
    "anger": "red", "anticipation": "orange", "disgust": "purple", "fear": "black",
    "joy": "yellow", "sadness": "blue", "surprise": "white", "trust": "green", "neutral": "grey",
}

# How each emotion is shown: its colour's name and hex code.
EMOTION_COLOURS = {
    "anger": ("red", "#E01E1E"),
    "anticipation": ("violet", "#8F00FF"),
    "disgust": ("moss green", "#8A9A5B"),
    "fear": ("dark red", "#8B0000"),
    "joy": ("yellow", "#FFD700"),
    "sadness": ("midnight blue", "#191970"),
    "surprise": ("orange", "#FF8C00"),
    "trust": ("calm green", "#5DBB8A"),
    "neutral": ("gray", "#808080"),
}


def palette(licence_mode: str | None = "commercial") -> list:
    """(name, hex) for each of the model's colour outputs, as it is shown.

    A commercial model learned each output in EMOTION_SLOTS as one emotion, so the output is
    shown in that emotion's colour (EMOTION_COLOURS). A research model learned the NRC
    lexicon's real colours, so its outputs keep them. Checkpoints older than licence modes
    were research models.
    """
    if licence_mode != "commercial":
        return [(name, COLOURS[name]) for name in COLOUR_NAMES]
    shown = {slot: EMOTION_COLOURS[emotion] for emotion, slot in EMOTION_SLOTS.items()}
    return [shown.get(name, (name, COLOURS[name])) for name in COLOUR_NAMES]

# Data sources per licence mode (see unikoodi.licences).
LICENCE_SOURCES = {
    "commercial": ["goemotions", "xed", "brighter", "gutenberg", "wikipedia"],
    "research": ["goemotions", "xed", "brighter", "gutenberg", "wikipedia", "dair-emotion", "nrc-colour",
                 "nrc-emotion", "tweet-eval", "empathetic-dialogues", "daily-dialog", "meld",
                 "fer2013", "affectnet", "rafdb"],
}

# GoEmotions' 28 labels mapped onto Plutchik's wheel.
GO_NAMES = ["admiration", "amusement", "anger", "annoyance", "approval", "caring", "confusion",
            "curiosity", "desire", "disappointment", "disapproval", "disgust", "embarrassment",
            "excitement", "fear", "gratitude", "grief", "joy", "love", "nervousness", "optimism",
            "pride", "realization", "relief", "remorse", "sadness", "surprise", "neutral"]
GO_TO_PLUTCHIK = {
    "admiration": ["trust"], "amusement": ["joy"], "anger": ["anger"], "annoyance": ["anger"],
    "approval": ["trust"], "caring": ["trust"], "confusion": ["surprise"],
    "curiosity": ["anticipation"], "desire": ["anticipation"], "disappointment": ["sadness"],
    "disapproval": ["disgust"], "disgust": ["disgust"], "embarrassment": ["sadness"],
    "excitement": ["joy", "anticipation"], "fear": ["fear"], "gratitude": ["joy", "trust"],
    "grief": ["sadness"], "joy": ["joy"], "love": ["joy", "trust"], "nervousness": ["fear"],
    "optimism": ["anticipation", "joy"], "pride": ["joy"], "realization": ["surprise"],
    "relief": ["joy"], "remorse": ["sadness"], "sadness": ["sadness"], "surprise": ["surprise"],
    "neutral": ["neutral"],
}
DAIR_NAMES = ["sadness", "joy", "love", "anger", "fear", "surprise"]
DAIR_TO_PLUTCHIK = {"sadness": ["sadness"], "joy": ["joy"], "love": ["joy", "trust"],
                    "anger": ["anger"], "fear": ["fear"], "surprise": ["surprise"]}
