# /// script
# dependencies = ["numpy"]
# ///
"""Unit Arcade in a web browser: the pygbag entry point.

scripts/build_web.sh copies this file, the arcade's games (examples/), the pure-Python
unikoodi core, the fonts and a little chess data into one folder, and pygbag turns that
into a web page (WebAssembly). Every game is the desktop code, unchanged: its loop is async,
so the browser gets to draw between frames.
"""
import asyncio
import sys
from pathlib import Path

import numpy  # noqa: F401  (named here so pygbag fetches it before the games import it)
import pygame  # noqa: F401

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
sys.path[:0] = [str(HERE / "examples"), str(HERE)]

import unit_arcade  # noqa: E402


async def main():
    await unit_arcade.arcade()


asyncio.run(main())
