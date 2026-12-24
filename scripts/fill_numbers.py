"""Fill the measured numbers in an HTML page (the Hackster diagram) from results/.

  python3 scripts/fill_numbers.py images/hackster/how-this-works.html           # rewrite in place
  python3 scripts/fill_numbers.py images/hackster/how-this-works.html --check   # exit 1 if stale

A number in the page is a span that names its source, and the span's text is rewritten from it:

  <span data-num="results/board-live-lounge-grid.json#encoder_ms_mean|{:.0f} ms">63 ms</span>
  <span data-num="results/bench-surprise-nf8c3s2.log~one surprise window .*?: ([0-9.]+)|{:.0f} ms">509 ms</span>

`file.json#a.b` reads a key path (list indexes as numbers), `file~regex` the first group of the
first line that matches; after `|` comes the format. Use the source the README and the video use
for the same figure (results/claims.tsv), so a reader never meets two values for one thing.
"""
import argparse
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPAN = re.compile(r'(<span data-num="([^"]+)">)(.*?)(</span>)')


def value(src):
    src, fmt = src.rsplit("|", 1) if "|" in src else (src, "{}")
    if "#" in src:
        path, keys = src.split("#", 1)
        v = json.load(open(os.path.join(ROOT, path)))
        for k in keys.split("."):
            v = v[int(k)] if isinstance(v, list) else v[k]
    else:
        path, rx = src.split("~", 1)
        for line in open(os.path.join(ROOT, path)):
            m = re.search(rx, line)
            if m:
                v = float(m.group(1))
                break
        else:
            raise SystemExit(f"{path}: no line matches {rx!r}")
    return fmt.format(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("html")
    ap.add_argument("--check", action="store_true", help="only report numbers that differ from results/")
    a = ap.parse_args()
    page = open(a.html).read()
    stale = []

    def fill(m):
        new = value(m.group(2).replace("&amp;", "&"))
        if new != m.group(3):
            stale.append(f"{m.group(3)!r} -> {new!r} ({m.group(2)})")
        return m.group(1) + new + m.group(4)

    out, n = SPAN.subn(fill, page)
    for s in stale:
        print(("stale: " if a.check else "filled: ") + s)
    if a.check:
        print(f"{a.html}: {n} numbers, {len(stale)} stale")
        sys.exit(1 if stale else 0)
    if stale:
        open(a.html, "w").write(out)
    print(f"{a.html}: {n} numbers from results/, {len(stale)} changed")


if __name__ == "__main__":
    main()
