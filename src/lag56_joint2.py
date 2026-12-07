"""Follow-up to lag56_joint: expected counts from English place by place.  For even-sum words of
7..10 runes the joint reading gives every determined place an exponent of g.  For every pair of
determined places the predicted hit count is the English share of equal runes at exactly these
two places in words of this length (Emerson + Mabinogion in rune spelling); chance is 1/29.
Groups: by distance, and by whether the pair lies inside one block of five places or straddles."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK, agx_lib
N = 29
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L); ws = np.add.reduceat(c, first); beta = ws % 2
toks = agx_lib.english_tokens()
ENG = {}
for l in range(7, 11):
    M = np.array([t for t in toks if len(t) == l])
    for i in range(l):
        for j in range(i + 1, l): ENG[(l, i, j)] = float((M[:, i] == M[:, j]).mean())
    print(f"English words of {l} runes: {len(M)}")


def expo(l):
    e = {}
    for j in range(l - 5): e[j] = j
    for j in range(5, l):
        if j - 5 in e: e[j] = e[j - 5]
    return e


MULT = {d: pow(27, d % 28, N) for d in range(-10, 11)}
rows = {}
for cls in (0, 1):
    for q in np.flatnonzero((beta == cls) & (L >= 7) & (L <= 10)):
        l = int(L[q]); x = c[first[q]:first[q] + l]; e = expo(l)
        for i in e:
            for j in e:
                if j <= i: continue
                d = e[j] - e[i]; ok = (8 + MULT[d] * (x[i] - 8)) % N == x[j]
                kind = "input: echo" if j - i == 5 else "input: lag 6" if j - i == 6 else ("straddles" if i < 5 <= j else "inside one block")
                r = rows.setdefault((cls, kind, j - i), [0, 0, 0.0]); r[0] += ok; r[1] += 1; r[2] += ENG[(l, i, j)]
for cls, nm in ((0, "EVEN-sum words"), (1, "ODD-sum words")):
    print(nm + ": kind, distance: hits of pairs | chance | English if the reading holds")
    tot = {}
    for (cl, kind, dist), (h, t, e) in sorted(rows.items()):
        if cl != cls: continue
        print(f"   {kind:17s} distance {dist}: {h:3d} of {t:4d} | {t / N:5.1f} | {e:5.1f}")
        a = tot.setdefault(kind if dist >= 3 else kind + ", distance 1-2", [0, 0, 0.0]); a[0] += h; a[1] += t; a[2] += e
    for k, (h, t, e) in tot.items(): print(f"   SUM {k}: {h} of {t} | chance {t / N:.1f} | English {e:.1f}")
