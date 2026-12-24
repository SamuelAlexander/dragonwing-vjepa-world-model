#!/bin/bash
# Rebuild the Hackster PNGs in images/hackster/ in brand v4 (petrol and copper):
#   the README's tables (the studio brand's article_pngs.py draws them with the mark),
#   the how-it-works diagram (how-this-works.html, the studio diagram template; its numbers filled from results/ by
#   fill_numbers.py, on the `low` ground, shot with shoot.mjs,
#   then the mark on its margins by render.py), and the input frame on its own (input-frame.jpg).
#   scripts/hackster_pngs.sh
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f .local.env ] && . ./.local.env
STUDIO=${STUDIO:?set STUDIO to the folder that holds brand/tools (article_pngs.py, shoot.mjs, render.py)}
TMP=$(mktemp -d)
/usr/bin/python3 "$STUDIO/brand/tools/article_pngs.py" README.md --out images/hackster
# the lounge frame as a picture of its own for the story, with the mark; the diagram embeds
# the unmarked diagram-input.jpg and carries its own mark (one mark per picture)
"${PY:-venv/bin/python}" -I scripts/add_bug.py images/hackster/diagram-input.jpg images/hackster/input-frame.jpg
# the diagram's measured numbers, from the same results/ files the README and the video use
python3 -I scripts/fill_numbers.py images/hackster/how-this-works.html
mkdir -p images/hackster/assets
# the diagram's outputs: the two 2x2 explainers of images/board-vanish.jpg (run 3, the same
# frame of both clips), each without the footer line (the right one's footer holds the mark)
"${PY:-venv/bin/python}" -I -c '
from PIL import Image
im = Image.open("images/board-vanish.jpg")
im.crop((0, 0, 960, 688)).save("images/hackster/assets/vanish-edit.jpg", quality=92)
im.crop((960, 0, 1920, 688)).save("images/hackster/assets/vanish-original.jpg", quality=92)'
cat > "$TMP/brand.json" <<JSON
{"seed": 11, "assets": [
 {"kind": "ground", "name": "low", "size": [1600, 1200], "out": "images/hackster/assets/ground-low-1600x1200.png"},
 {"kind": "mark", "src": "$TMP/how-this-works-raw.png", "out": "images/hackster/how-this-works.png"}]}
JSON
"$STUDIO/brand/tools/render.py" "$TMP/brand.json" --only ground
cat > "$TMP/shots.json" <<JSON
[{"url": "file://$PWD/images/hackster/how-this-works.html", "out": "$TMP/how-this-works-raw.png", "w": 1600, "h": 1200}]
JSON
/opt/homebrew/bin/node "$STUDIO/brand/tools/shoot.mjs" "$TMP/shots.json"
"$STUDIO/brand/tools/render.py" "$TMP/brand.json" --only mark
rm -rf "$TMP"
