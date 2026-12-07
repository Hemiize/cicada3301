"""Depth between the 14 titled segments: if the key restarts at every titled start with the same
stream, two segments aligned at their starts are enciphered with the same key values, and the pair
(rune of A at place i, rune of B at place i) is not independent (additive cipher: A - B has the
uneven histogram of 'English minus English', IoC x 29 about 1.2).  All pairs of segments, alignment
shifts -6..+6, statistics: IoC of the difference, of the sum, and the chi-square of the pair table
(any cipher); the same on the steps."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from solved import S
from fingerprint import prose_corpus
N = 29; rng = np.random.default_rng(6)
CUTS = {7: [0], 8: [0, 119, 812], 9: [0], 11: [0], 12: [0], 13: [0, 1433], 14: [0, 1468], 15: [0, 3008]}
segs = []
for k, cs in CUTS.items():
    r = np.array(lp.idx(S[k]), dtype=np.int64)
    for a, b in zip(cs, cs[1:] + [len(r)]):
        segs.append((f"{k}@{a}", r[a:b]))


def ioc_z(v):
    h = np.bincount(v, minlength=N).astype(float); n = h.sum()
    k = (h * (h - 1)).sum() / (n * (n - 1)) * N
    return k, (k - 1) / np.sqrt(2 * (N - 1) / (n * (n - 1)))


def pooled(view, shift, pairs):
    """pool all segment pairs at one alignment shift: coincidences of A - B and A + B"""
    d = []; s = []
    for (na, A), (nb, B) in pairs:
        a = view(A); b = view(B)
        if shift >= 0:
            a = a[shift:]
        else:
            b = b[-shift:]
        m = min(len(a), len(b))
        if m >= 20:
            d.append((a[:m] - b[:m]) % N); s.append((a[:m] + b[:m]) % N)
    return np.concatenate(d), np.concatenate(s)


runes = lambda r: r
steps = lambda r: (r[1:] - r[:-1]) % N
pairs = [(segs[i], segs[j]) for i in range(len(segs)) for j in range(i + 1, len(segs))]
print(f"{len(segs)} segments: " + ", ".join(f"{n} ({len(r)})" for n, r in segs))
for vn, view in (("runes", runes), ("steps", steps)):
    rows = []
    for sh in range(-6, 7):
        d, s = pooled(view, sh, pairs); kd, zd = ioc_z(d); ks, zs = ioc_z(s); rows.append((sh, len(d), kd, zd, ks, zs))
    print(f"{vn}, all {len(pairs)} pairs pooled, by alignment shift (IoC x 29 of A - B / A + B):")
    print("   " + "  ".join(f"{sh:+d}: {kd:.3f}/{ks:.3f}" for sh, n, kd, zd, ks, zs in rows) + f"   ({rows[6][1]} rune pairs at shift 0; largest z {max(max(r[3], r[5]) for r in rows):+.1f})")
    # every pair alone at shift 0
    best = []
    for (na, A), (nb, B) in pairs:
        a = view(A); b = view(B); m = min(len(a), len(b))
        if m < 80:
            continue
        for nm, v in (("A - B", (a[:m] - b[:m]) % N), ("A + B", (a[:m] + b[:m]) % N)):
            k, z = ioc_z(v); best.append((z, na, nb, nm, k, m))
    best.sort(reverse=True)
    print(f"   single pairs at shift 0 ({len(best)} tests): largest " + "; ".join(f"{na} / {nb} {nm}: {k:.3f} on {m} (z {z:+.1f})" for z, na, nb, nm, k, m in best[:4]))
# control
eng = np.array(prose_corpus("runes", "train")); key = rng.integers(0, N, 4000)
A = (eng[:700] + key[:700]) % N; B = (eng[5000:5300] + key[:300]) % N
k, z = ioc_z((A[:300] - B) % N); print(f"control, two English texts under the same key stream, 300 runes: IoC x 29 of A - B = {k:.3f} (z {z:+.1f})")
