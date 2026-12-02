"""Where unikoodi keeps data, digested Units and models.

Everything lives under one home folder (the current working directory unless
UNIKOODI_HOME is set). Each location can also be set on its own:

    UNIKOODI_HOME        base folder                       default: current directory
    UNIKOODI_DATA        downloaded raw data               default: $HOME/library
    UNIKOODI_UNITS       digested .unit files              default: $HOME/unit_library
    UNIKOODI_MODEL_DIR   model checkpoints and metrics     default: $HOME/models

Values are read when called, so they can be changed at run time (handy in tests).
"""
from __future__ import annotations

import os
from pathlib import Path


def home() -> Path:
    return Path(os.environ.get("UNIKOODI_HOME") or os.getcwd())


def data_dir() -> Path:
    """Raw downloads: books/, emotion/, wikipedia/, llm/."""
    return Path(os.environ.get("UNIKOODI_DATA") or home() / "library")


def units_dir() -> Path:
    """Digested Units: books/, wikipedia/, <dataset>/."""
    return Path(os.environ.get("UNIKOODI_UNITS") or home() / "unit_library")


def models_dir() -> Path:
    """Model checkpoints, training metrics and logs."""
    return Path(os.environ.get("UNIKOODI_MODEL_DIR") or home() / "models")


def wiki_dump(name: str) -> Path:
    """A downloaded Wikipedia dump, e.g. wiki_dump("fiwiki")."""
    return data_dir() / "wikipedia" / f"{name}-latest-pages-articles.xml.bz2"
