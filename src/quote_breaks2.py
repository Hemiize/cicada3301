"""Independent placement of the quotation marks: from the raw image measurement in
audit_quotes.txt (page, text line, runes before the mark on that line) to a rune offset, using
only the line structure of the transcription.  No snapping to word boundaries.  Reports the
distance of each mark from the nearest printed word boundary, and the same for marks moved by
-1 / +1 rune (the measurement is good to about one rune)."""
import sys, os, re, ast
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from solved import S
from words2 import word_spans2
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
# transcription pages: walk sections 0..17 in order, '%' ends a page (page index as in audit_segments)
pages = {}; pg = 0
for k in range(0, 18):
    t = S[k]; r = 0; line = []; lines = []; start = 0
    def flush():
        global lines, line
    cur = {"sec": k, "lines": []}; ls = 0
    for ch in t:
        if ch in lp.RUNE_IDX:
            r += 1
        elif ch == "/":
            cur["lines"].append((ls, r)); ls = r
        elif ch == "%":
            if r > ls:
                cur["lines"].append((ls, r)); ls = r
            pages.setdefault(pg, []).append(cur); pg += 1; cur = {"sec": k, "lines": []}
    if r > ls:
        cur["lines"].append((ls, r))
    if cur["lines"]:
        pages.setdefault(pg, []).append(cur)
print("transcription pages found:", len(pages), " (image pN = page N + 15)")
rows = []
for l in open(os.path.join(ROOT, "audit_quotes.txt"), encoding="utf-8"):
    m = re.match(r"p(\d+) \(transcription page (\d+)\).*runes/line (\[[^\]]*\]); quotes[^:]*: (\[.*\])", l)
    if not m:
        continue
    img = int(m.group(1)); tp = int(m.group(2)); rl = ast.literal_eval(m.group(3)); qs = ast.literal_eval(m.group(4))
    parts = pages.get(tp, [])
    tl = [(p["sec"], a, b) for p in parts for a, b in p["lines"]]
    print(f"p{img} (page {tp}): image lines {rl}; transcription lines {[b - a for _, a, b in tl]}")
    for li, before, on, x in qs:
        if li < len(tl):
            sec, a, b = tl[li]; rows.append((img, sec, a + before, li, before, on, b - a))
tot = 0
for d in (-1, 0, 1):
    hit = 0
    for img, sec, off, li, before, on, tlen in rows:
        sp = word_spans2(S[sec]); bounds = {a for a, b in sp} | {b for a, b in sp}
        hit += (off + d) in bounds
    print(f"marks moved by {d:+d} rune: {hit} of {len(rows)} on a printed word boundary")
p0 = sum(len(word_spans2(S[k])) for k in range(7, 16)) / sum(word_spans2(S[k])[-1][1] for k in range(7, 16))
print(f"chance for a random place: {p0:.3f}")
for img, sec, off, li, before, on, tlen in rows:
    sp = word_spans2(S[sec]); bounds = sorted({a for a, b in sp} | {b for a, b in sp}); d = min((abs(off - b), b) for b in bounds)
    print(f"   p{img} section {sec} line {li} runes before {before} (image line {on} runes, transcription line {tlen}): offset {off}, nearest boundary {d[1]} (distance {d[0]})")
