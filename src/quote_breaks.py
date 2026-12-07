"""Do the quotation marks, red-text boundaries and the margin marker seen on the page images
(audit_segments.txt, positions +-1 rune) fall at printed word breaks or inside printed words?
If the printed word breaks are the plaintext's, an opening or closing quotation mark must sit at a
word break.  Chance: share of rune positions that are word boundaries."""
import sys, os, re
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from solved import S
from words2 import word_spans2
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
marks = []
for l in open(os.path.join(ROOT, "audit_segments.txt"), encoding="utf-8"):
    m = re.match(r"^(\d+) (\d+) (\d+) (quote_mark|red_\w+)", l)
    if m:
        marks.append((int(m.group(1)), int(m.group(2)), m.group(4), l.strip()))
tot_b = tot_r = 0
for k in range(7, 16):
    sp = word_spans2(S[k]); tot_b += len(sp); tot_r += sp[-1][1]
p0 = tot_b / tot_r
print(f"share of rune positions that are a word boundary: {p0:.3f}; within +-1 rune of a boundary: about {min(1, 3 * p0):.2f} (upper bound)")
hit0 = hit1 = 0
for k, off, kind, raw in marks:
    sp = word_spans2(S[k]); bounds = sorted({a for a, b in sp} | {b for a, b in sp})
    d = min(abs(off - b) for b in bounds); near = min(bounds, key=lambda b: abs(off - b))
    w = next(((a, b) for a, b in sp if a <= off < b), None)
    # the marker characters right at the boundary
    t = S[k]; r = 0; ctx = ""
    for i, ch in enumerate(t):
        if ch in lp.RUNE_IDX:
            if r == near:
                j = i - 1; pre = ""
                while j >= 0 and t[j] not in lp.RUNE_IDX:
                    pre = t[j] + pre; j -= 1
                ctx = pre; break
            r += 1
    hit0 += d == 0; hit1 += d <= 1
    print(f"  section {k:2d} offset {off:5d} {kind:28s} distance to the nearest word boundary {d} (word {w}, marks before the boundary {ctx!r})")
n = len(marks)
print(f"{n} marks: exactly on a boundary {hit0}, within one rune {hit1}")
