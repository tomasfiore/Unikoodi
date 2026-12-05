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
cp examples/{unitgame,unit_arcade,unit_breaker,unit_racer,unit_rally,unit_chess,unit_morphy}.py "$STAGE/examples/"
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
echo "built $OUT/ ($(du -sh "$OUT" | cut -f1)): upload its files to a folder on your website"

if [ "${1:-}" = "--serve" ]; then
    echo "serving http://localhost:8000 (Ctrl-C stops)"
    cd "$OUT" && "$PY" -m http.server 8000
fi
