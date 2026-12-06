"""Key-reuse ('depth') tests on the unsolved sections.
1. Column IoC when lines / pages / sections are stacked (key restart per unit),
   also right-aligned (key counted from the end of the unit).
2. Coincidence count at every lag of the whole concatenated text.
3. Cross-correlation between every pair of sections at every shift."""
import sys, os, math, random
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S

N = 29
secs, pages, lines = [], [], []
for k in range(7, 16):
    c = lp.idx(S[k])
    if len(c) > 20:
        secs.append(c)
    for pg in S[k].split("%"):
        if len(lp.idx(pg)) > 20:
            pages.append(lp.idx(pg))
        for ln in pg.split("/"):
            if lp.idx(ln):
                lines.append(lp.idx(ln))


def col_ioc(units, right=False, mincol=8):
    cols = {}
    for u in units:
        u = u[::-1] if right else u
        for i, x in enumerate(u):
            cols.setdefault(i, []).append(x)
    tot = w = 0
    for i, col in cols.items():
        if len(col) >= mincol:
            n = len(col)
            cnt = np.bincount(col, minlength=N)
            tot += (cnt * (cnt - 1)).sum() / (n * (n - 1)) * N * n
            w += n
    return tot / w, w


rnd = random.Random(1)
print("stacked-unit column IoC (shifted English ~1.7, random ~1.0):")
for name, units in (("lines", lines), ("pages", pages), ("sections", secs)):
    for right in (False, True):
        v, w = col_ioc(units, right, 8 if name != "sections" else 6)
        base = []
        for _ in range(20):
            sim = [[rnd.randrange(N) for _ in u] for u in units]
            base.append(col_ioc(sim, right, 8 if name != "sections" else 6)[0])
        sd = np.std(base)
        print(f"  {name:8s} {'right' if right else 'left '}-aligned: {v:.3f} over {w} runes (random {np.mean(base):.3f} ± {sd:.3f}, z={(v-np.mean(base))/sd:+.1f})")

U = np.array([x for s in secs for x in s])
n = len(U)
zs = []
for L in range(1, n - 200):
    h = int((U[L:] == U[:-L]).sum()); m = n - L; e = m / N
    zs.append(((h - e) / math.sqrt(e * 28 / 29), L, h, round(e)))
zs_sorted = sorted(zs, reverse=True)
print(f"\nwhole-text coincidences, lags 1..{n-200}: top", [(round(z, 1), L, h, e) for z, L, h, e in zs_sorted[:5]])
print("  expected maximum by chance over", len(zs), "lags: about +%.1f" % math.sqrt(2 * math.log(len(zs))))

best = []
tests = 0
A = [np.array(s) for s in secs]
for i in range(len(A)):
    for j in range(i + 1, len(A)):
        a, b = A[i], A[j]
        for sh in range(-(len(b) - 150), len(a) - 150):
            lo, hi = max(0, sh), min(len(a), sh + len(b))
            x, y = a[lo:hi], b[lo - sh:hi - sh]
            m = hi - lo; e = m / N
            h = int((x == y).sum())
            best.append(((h - e) / math.sqrt(e * 28 / 29), i + 7 + (i >= 3), j + 7 + (j >= 3), sh, h, round(e)))
            tests += 1
best.sort(reverse=True)
print(f"\nsection-pair cross-correlation, {tests} shifts: top", [(round(z, 1), a, b, sh, h, e) for z, a, b, sh, h, e in best[:5]])
print("  expected maximum by chance: about +%.1f" % math.sqrt(2 * math.log(tests)))
