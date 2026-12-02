"""unikoodi — text, pictures and corpora as 5-ary Units.

A Unit holds a string as a tree in which every node has exactly five children: a text
of length n is padded to 5**d characters and addressed by paths of d digits 0-4.

    >>> from unikoodi import Unit
    >>> u = Unit("hello world, this is unit")
    >>> u.depth(), u.path_of(7), u.get((1, 2))
    (2, (1, 2), 'o')

The core (Unit, UnitWriter, .unit files) has no dependencies. Optional parts:

    unikoodi.image     pictures <-> Units                      pip install 'unikoodi[image]'
    unikoodi.corpus    corpora -> Units, streaming, analysis   pip install 'unikoodi[corpus]'
    unikoodi.emotion   emotion -> colour model over Units      pip install 'unikoodi[emotion]'
    unikoodi.viewer    local web viewer                        pip install 'unikoodi[viewer]'
"""
from . import cells
from .unit import BRANCH, HEADER_SIZE, Unit, UnitWriter

__version__ = "0.1.0"
__all__ = ["BRANCH", "HEADER_SIZE", "Unit", "UnitWriter", "cells", "__version__"]
