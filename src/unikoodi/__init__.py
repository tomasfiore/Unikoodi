"""unikoodi — text, pictures and corpora as 5-ary Units.

A Unit holds a sequence of cells as a tree in which every node has exactly five children.
Each leaf is one cell: a word, an int, a bool, a Colour, a unorm (0.0-1.0) or empty.
Text becomes words; n cells are padded to 5**d and addressed by paths of d digits 0-4.

    >>> from unikoodi import Unit
    >>> u = Unit("hello world, this is unit")
    >>> u.depth(), u.path_of(3), u.get((0, 3))
    (2, (0, 3), ',')

The core (Unit, cells, UnitWriter, .unit files) has no dependencies. Optional parts:

    unikoodi.image     pictures fitted into Units (lossy)       pip install 'unikoodi[image]'
    unikoodi.picture   pictures as Units, pixel for pixel       pip install 'unikoodi[image]'
    unikoodi.corpus    corpora -> Units, streaming, analysis    pip install 'unikoodi[corpus]'
    unikoodi.emotion   emotion -> colour model over Units       pip install 'unikoodi[emotion]'
    unikoodi.viewer    local web viewer                         pip install 'unikoodi[viewer]'
"""
from . import cells
from .cells import Colour
from .unit import BRANCH, HEADER_SIZE, Unit, UnitWriter

__version__ = "0.1.0"
__all__ = ["BRANCH", "HEADER_SIZE", "Colour", "Unit", "UnitWriter", "cells", "__version__"]
