#!/usr/bin/env bash
# Build Unit Arcade as a web page with pygbag (pygame-ce compiled to WebAssembly).
#
#   scripts/build_web.sh            # -> build/unit-arcade/: upload this folder to a website
#   scripts/build_web.sh --serve    # ... and try it at http://localhost:8000
#
# Only what the arcade needs goes in: the games (examples/), the pure-Python unikoodi core
# (Unit and cells: no torch, no corpus), the DejaVu fonts (a browser has no system fonts),
# the Morphy chess engine's book and a few master games for the replays.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
STAGE=build/arcade-web          # pygbag names the app after this folder
OUT=build/unit-arcade

rm -rf "$STAGE" "$OUT"
mkdir -p "$STAGE/examples/fonts" "$STAGE/unikoodi" "$STAGE/library/chess/morphy" "$STAGE/library/chess/games"
cp web/main.py "$STAGE/main.py"
cp examples/{unitgame,unit_arcade,unit_breaker,unit_racer,unit_rally,unit_chess,unit_morphy,unit_hopper,unit_kart,unitsound,unitpad,unittouch,unitpixel}.py "$STAGE/examples/"
cp src/unikoodi/{__init__,cells,unit}.py "$STAGE/unikoodi/"
FONTS=${FONTS:-/usr/share/fonts/truetype/dejavu}
cp "$FONTS/DejaVuSansMono.ttf" "$FONTS/DejaVuSans.ttf" "$STAGE/examples/fonts/"
if [ -f /usr/share/doc/fonts-dejavu-core/copyright ]; then
    cp /usr/share/doc/fonts-dejavu-core/copyright "$STAGE/examples/fonts/LICENSE-DejaVu.txt"
fi
cp library/chess/morphy/morphy.unit "$STAGE/library/chess/morphy/" 2>/dev/null \
    || echo "note: no Morphy book (python examples/unit_morphy.py build); the Morphy level is left out"
for name in Morphy DeLaBourdonnais McDonnell Zukertort Staunton Anderssen Capablanca; do
    cp "library/chess/games/$name.pgn" "$STAGE/library/chess/games/" 2>/dev/null || true
done

"$PY" -m pygbag --build --title "Unit Arcade" --app_name unit-arcade "$STAGE"
cp -r "$STAGE/build/web" "$OUT"

# Phones: a fixed viewport (no pinch zoom), no scrolling or text selection while playing, and a
# hint to turn the phone sideways when it is held upright.
"$PY" - "$OUT/index.html" <<'PATCH'
import re, sys
path = sys.argv[1]
page = open(path, encoding="utf-8").read()
page = re.sub(r'<meta name="viewport"[^>]*>\s*', "", page)
head = """<meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1, user-scalable=no, viewport-fit=cover">
<meta name="mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-capable" content="yes">
<style>
html, body { touch-action: none; overscroll-behavior: none; -webkit-user-select: none; user-select: none;
             -webkit-touch-callout: none; -webkit-tap-highlight-color: transparent; }
canvas { touch-action: none; }
#unit-rotate { display: none; position: fixed; inset: 0; z-index: 1000; background: #090c16; color: #f0d860;
               font: 600 22px/1.4 sans-serif; align-items: center; justify-content: center; text-align: center; }
@media (orientation: portrait) and (max-width: 900px) { #unit-rotate { display: flex; } }
</style>
"""
page = page.replace("</head>", head + "</head>", 1)
page = re.sub(r"(<body[^>]*>)", r'\1\n<div id="unit-rotate">Turn your phone sideways to play &#x21bb;</div>', page, count=1)
open(path, "w", encoding="utf-8").write(page)
PATCH
echo "built $OUT/ ($(du -sh "$OUT" | cut -f1)): upload its files to a folder on your website"

if [ "${1:-}" = "--serve" ]; then
    echo "serving http://localhost:8000 (Ctrl-C stops)"
    cd "$OUT" && "$PY" -m http.server 8000
fi
