"""unikoodi — text, pictures and corpora as 5-ary Units.

    unikoodi corpus  …    digest corpora into Units, read and analyse them    [corpus]
    unikoodi emotion …    train / run the emotion -> colour model              [emotion]
    unikoodi viewer  …    local web viewer for Units, the model and the cube   [viewer]
    unikoodi image   …    a picture fitted into a 5**m square Unit (lossy)     [image]
    unikoodi picture …    a picture as a Unit and back, pixel for pixel        [image]
    unikoodi talk    …    messages as Units: read, wait for and answer them (viewer: /talk)
    unikoodi info FILE    header of a .unit file

Each command has its own --help. Brackets name the pip extra a command needs.
"""
from __future__ import annotations

import json
import sys

from . import __version__

COMMANDS = {
    "corpus": ("unikoodi.corpus.cli", "corpus"),
    "emotion": ("unikoodi.emotion.cli", "emotion"),
    "viewer": ("unikoodi.viewer.server", "viewer"),
    "image": ("unikoodi.image", "image"),
    "picture": ("unikoodi.picture", "image"),
    "talk": ("unikoodi.talk", ""),
}


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__.strip())
        return 0
    if argv[0] in ("-V", "--version"):
        print(f"unikoodi {__version__}")
        return 0
    command, rest = argv[0], argv[1:]
    if command == "info":
        from .unit import Unit
        for path in rest:
            print(json.dumps({"file": path, **Unit.peek(path)}, ensure_ascii=False, indent=1))
        return 0
    if command not in COMMANDS:
        print(f"unknown command {command!r}; try: {', '.join(COMMANDS)}, info", file=sys.stderr)
        return 2
    module, extra = COMMANDS[command]
    try:
        __import__(module, fromlist=["main"]).main(rest)
    except ModuleNotFoundError as e:
        if e.name not in OPTIONAL:  # a real bug, not a missing extra
            raise
        print(f"`unikoodi {command}` needs the {extra!r} extra: pip install 'unikoodi[{extra}]'  "
              f"(missing: {e.name})", file=sys.stderr)
        return 1
    return 0


# Top-level modules of the optional dependencies; a missing one means a missing extra.
OPTIONAL = {"PIL", "numpy", "torch", "pyarrow", "mwparserfromhell"}


if __name__ == "__main__":
    sys.exit(main())
