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
WINDOW = BRANCH ** WINDOW_DEPTH  # 125 characters: the model reads one depth-3 branch at a time
SEGMENT = BRANCH ** 2            # training inputs are trimmed to whole 25-character branches

EMOTIONS = ["anger", "anticipation", "disgust", "fear", "joy", "sadness", "surprise", "trust"]
LABELS = EMOTIONS + ["neutral"]
NEUTRAL = LABELS.index("neutral")

# The 11 colours of the NRC Word-Colour Association Lexicon.
COLOURS = {
    "white": "#FFFFFF", "black": "#000000", "red": "#E01E1E", "green": "#1E9E3C",
    "yellow": "#FFD700", "blue": "#1F4FD8", "brown": "#7B4A1E", "pink": "#FF8FB8",
    "purple": "#7A2E9E", "orange": "#FF8C00", "grey": "#808080",
}
COLOUR_NAMES = list(COLOURS)

# Emotion -> colour, after Plutchik's wheel of emotions (joy yellow, trust green, sadness
# blue, disgust purple, anger red, anticipation orange; fear and surprise are dark green
# and light blue on the wheel, here black and white so every emotion has its own colour).
# Used as the colour targets in "commercial" training, which avoids the non-commercial
# NRC lexicons.
EMOTION_COLOURS = {
    "anger": "red", "anticipation": "orange", "disgust": "purple", "fear": "black",
    "joy": "yellow", "sadness": "blue", "surprise": "white", "trust": "green", "neutral": "grey",
}

# Data sources per licence mode (see unikoodi.licences).
LICENCE_SOURCES = {
    "commercial": ["goemotions", "xed", "gutenberg", "wikipedia"],
    "research": ["goemotions", "xed", "gutenberg", "wikipedia", "dair-emotion", "nrc-colour", "nrc-emotion"],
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
