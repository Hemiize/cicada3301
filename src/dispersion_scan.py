"""Is the rune stream more even than chance (balanced on purpose)?  Counts of each rune in blocks
of B runes: chi-square summed over blocks, and the number of distinct runes per block, against
random streams with the same shortage of doubles (first-order chain fitted to the text: equal
neighbours with the observed rate, all other steps uniform).  Blocks by rune number, and by
word-anchored classes (place in word, parity of the word sum)."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
N = 29; rng = np.random.default_rng(41)
Ly = CK.layout(); c = Ly["c"].astype(int); n = len(c); sec = Ly["sec"]
pd = (c[1:] == c[:-1]).mean()


def sim():
    x = np.empty(n, int); x[0] = rng.integers(N); u = rng.random(n); st = rng.integers(1, N, n)
    for i in range(1, n): x[i] = x[i - 1] if u[i] < pd else (x[i - 1] + st[i]) % N
    return x


def stats(x, B, off=0):
    m = (len(x) - off) // B; y = x[off:off + m * B].reshape(m, B)
    t = np.zeros((m, N)); np.add.at(t, (np.repeat(np.arange(m), B), y.ravel()), 1)
    return ((t - B / N) ** 2 / (B / N)).sum(), (t > 0).sum(1).mean()


sims = [sim() for _ in range(300)]
print(f"{n} runes; equal neighbours {pd * 100:.2f} %")
print("block size: chi-square z (negative = more even than chance) | distinct runes per block z")
for B in (5, 8, 10, 14, 15, 20, 25, 28, 29, 30, 40, 50, 58, 87, 100, 116, 145, 200, 290, 400, 580, 1000):
    r = stats(c, B); nu = np.array([stats(s, B) for s in sims])
    print(f"   B = {B:4d}: chi-square {r[0]:9.1f}  z {(r[0] - nu[:, 0].mean()) / nu[:, 0].std():+.2f} | distinct {r[1]:.3f}  z {(r[1] - nu[:, 1].mean()) / nu[:, 1].std():+.2f}")
# per section totals
for k in range(7, 16):
    m = sec == k
    if m.sum() < 100: continue
    t = np.bincount(c[m], minlength=N); x = ((t - m.sum() / N) ** 2 / (m.sum() / N)).sum()
    print(f"   section {k}: {m.sum()} runes, chi-square {x:.1f} on 28")
# gaps between occurrences of the same rune: distribution against geometric
gaps = []
for r in range(N):
    p = np.flatnonzero(c == r); gaps.append(np.diff(p))
g = np.concatenate(gaps)
def gh(x):
    gg = np.concatenate([np.diff(np.flatnonzero(x == r)) for r in range(N)]); return np.bincount(np.minimum(gg, 120), minlength=121)
h = gh(c); hn = np.array([gh(s) for s in sims])
z = (h - hn.mean(0)) / np.maximum(hn.std(0), 1e-9)
print("gaps between equal runes, z by gap 1..60:")
print("   " + " ".join(f"{v:+.1f}" for v in z[1:61]))
print(f"   largest |z| {np.abs(z[1:120]).max():.2f}; null largest |z| {np.mean([np.abs((x - hn.mean(0)) / np.maximum(hn.std(0), 1e-9))[1:120].max() for x in hn]):.2f}")
print(f"   mean gap variance: {g.var():.1f}; null {np.mean([np.concatenate([np.diff(np.flatnonzero(s == r)) for r in range(N)]).var() for s in sims[:60]]):.1f}")
