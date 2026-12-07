"""Compare the transcription with the page images line by line: number of text lines per page and
number of rune glyphs per line (connected components of rune height).  Some runes are drawn in two
pieces, so the expected component count is fitted per rune type first; lines whose count still
differs are listed for inspection by eye.  Output: audit_linecheck.txt"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
import audit_quotes as AQ   # reuses analyse(); importing re-runs its page loop output file
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = open(os.path.join(ROOT, "audit_linecheck.txt"), "w", encoding="utf-8")


def P(*a):
    print(*a, file=OUT, flush=True)


raw = lp.load_raw().split("\n")
pages, cur = [], []
for l in raw:
    if l == "%":
        pages.append(cur); cur = []
    elif any(c in lp.RUNE_IDX for c in l):
        cur.append([lp.RUNE_IDX[c] for c in l if c in lp.RUNE_IDX])
pages.append(cur)

rows = []   # (page, line, image count, transcription runes)
for p in range(56):
    res = AQ.analyse(f"p{p}.jpg")
    tl = pages[p + 15]
    if res is None:
        P(f"p{p}: no image text"); continue
    H, nl, q, counts = res
    if nl != len(tl):
        P(f"p{p}: LINE COUNT DIFFERS image {nl} transcription {len(tl)}: image {counts} trans {[len(x) for x in tl]}")
        continue
    for i, (ci, t) in enumerate(zip(counts, tl)):
        rows.append((p, i, ci, t))
# fit: image count = sum over runes of k_r (k_r ~ 1 or 2), drop-cap lines miss one rune
X = np.zeros((len(rows), 29)); y = np.zeros(len(rows))
for j, (p, i, ci, t) in enumerate(rows):
    for r in t:
        X[j, r] += 1
    y[j] = ci
k, *_ = np.linalg.lstsq(X, y, rcond=None)
P("fitted components per rune: " + ", ".join(f"{lp.LAT[r]} {k[r]:.2f}" for r in range(29)))
kr = np.round(k)
bad = 0
for j, (p, i, ci, t) in enumerate(rows):
    exp = int(sum(kr[r] for r in t))
    if ci != exp:
        bad += 1
        P(f"  p{p} line {i}: image {ci} expected {exp} (diff {ci - exp:+d}) trans: {''.join(lp.LAT[r] + '.' for r in t)[:120]}")
P(f"lines compared {len(rows)}, lines with a count difference {bad}")
OUT.close()
