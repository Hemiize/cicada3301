"""Is the sharing between nearby even-sum words a matter of distance in RUNES?
Pairs of even-sum words up to 8 text words apart, same place j = 0..2 from the word start.
The rune distance of such a pair is the same for every j (start to start).  Agreement rate by
rune distance d = 1..60, and by d mod m (m = 2..14), against the permutation null (even-sum
words permuted among slots of the same length would change distances, so here the null is the
flat rate 1/29 corrected by the overall rate of pairs more than 20 words apart).
Also: the same split for runes NOT at the same place (place j against place k, any j, k < 5)
by rune distance of the two runes: if the stream distance mattered, off-place pairs at the same
rune distance would agree as often."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
N = 29
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L); ws = np.add.reduceat(c, first); beta = ws % 2
ev = np.flatnonzero(beta == 0)
K = 8; M = 5
rows = []   # (rune distance of the two runes, j, k, equal, word distance, same length)
for a_i, a in enumerate(ev):
    for b in ev[a_i + 1:]:
        if b - a > K: break
        for j in range(min(L[a], M)):
            for k in range(min(L[b], M)):
                rows.append((first[b] + k - first[a] - j, j, k, c[first[a] + j] == c[first[b] + k], b - a, L[a] == L[b]))
R = np.array(rows, dtype=int)
d, j, k, e, wd, sl = R.T
p0 = 1 / N
def z(m): n = m.sum(); x = e[m].sum(); return x, n, (x - n * p0) / np.sqrt(n * p0 * (1 - p0)) if n else 0.0
on = j == k; off = ~on
print("same place: %d of %d (z %+.2f); different places: %d of %d (z %+.2f)" % (*z(on), *z(off)))
print("different places with the SAME shift j - k as a function of k - j:")
for s in range(-4, 5):
    print(f"   k - j = {s:+d}: %d of %d (z %+.2f)" % z(k - j == s))
print("same place, by rune distance (start to start):")
line = ""
for dd in range(2, 61):
    x, n, zz = z(on & (d == dd))
    line += f" {dd}:{zz:+.1f}"
print(line)
print("different place, by rune distance of the two runes:")
line = ""
for dd in range(1, 61):
    x, n, zz = z(off & (d == dd))
    line += f" {dd}:{zz:+.1f}"
print(line)
print("same place, rune distance mod m: largest |z| per m")
for m in range(2, 15):
    zs = [z(on & (d % m == r))[2] for r in range(m)]
    print(f"   m = {m}: " + " ".join(f"{v:+.1f}" for v in zs))
print("same place, by rune-distance bands:")
for lo, hi in ((2, 5), (6, 9), (10, 14), (15, 19), (20, 29), (30, 44), (45, 80)):
    print(f"   {lo}-{hi}: %d of %d (z %+.2f)" % z(on & (d >= lo) & (d <= hi)), "| different length: %d of %d (z %+.2f)" % z(on & (d >= lo) & (d <= hi) & (sl == 0)), "| equal length: %d of %d (z %+.2f)" % z(on & (d >= lo) & (d <= hi) & (sl == 1)))
