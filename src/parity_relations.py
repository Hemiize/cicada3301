"""Does a relation between a word and its neighbours predict the word's parity flag?
Features (mod 29 unless noted): differences and sums of the word's first / second / last rune
with the first / second / last rune of each of the five words before and after; the same
restricted to equal length; chi-square of the 29 x 2 table (feature value x parity), turned
into z; plus the single cell "difference = 0" as its own z.  Null: flat (parity is balanced and
the features are near-uniform); the largest of the scan is compared with a permutation of the
parity labels inside each length (300 permutations)."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
N = 29
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L); ws = np.add.reduceat(c, first); beta = ws % 2
R = {"first": c[first], "last": c[first + L - 1], "second": np.where(L > 1, c[np.minimum(first + 1, len(c) - 1)], -1)}
feats = []   # (name, target index array, value array)
for d in list(range(-5, 0)) + list(range(1, 6)):
    a = np.arange(max(0, -d), nw - max(0, d)); b = a + d    # a = the word, b = the neighbour
    for x in R:
        for y in R:
            ok = (R[x][a] >= 0) & (R[y][b] >= 0)
            for op, f in (("-", (R[x][a] - R[y][b]) % N), ("+", (R[x][a] + R[y][b]) % N)):
                feats.append((f"{x} {op} {y} of the word {d:+d}", a[ok], f[ok]))
                eq = ok & (L[a] == L[b])
                feats.append((f"{x} {op} {y} of the word {d:+d}, equal length", a[eq], f[eq]))


def scan(bt):
    out = []
    for name, idx, val in feats:
        T = np.zeros((N, 2)); np.add.at(T, (val, bt[idx]), 1)
        E = np.outer(T.sum(1), T.sum(0)) / T.sum(); m = E > 0
        chi = ((T - E) ** 2 / np.where(m, E, 1))[m].sum(); df = (m.any(1).sum() - 1)
        n0 = T[0].sum(); z0 = (T[0, 0] - n0 * T[:, 0].sum() / T.sum()) / np.sqrt(max(n0, 1) * 0.25)
        out.append(((chi - df) / np.sqrt(2 * df), z0, name, int(T.sum()), int(T[0, 0]), int(n0)))
    return out


res = scan(beta)
rng = np.random.default_rng(1); mx = []; mz = []
for _ in range(300):
    bp = beta.copy()
    for l in np.unique(L):
        ix = np.flatnonzero(L == l); bp[ix] = bp[ix[rng.permutation(len(ix))]]
    r = scan(bp); mx.append(max(x[0] for x in r)); mz.append(max(abs(x[1]) for x in r))
print(f"{len(res)} features; largest chi-square z in permuted labels {np.mean(mx):.2f} +- {np.std(mx):.2f} (max {max(mx):.2f}); largest |z| of the zero cell {np.mean(mz):.2f} +- {np.std(mz):.2f} (max {max(mz):.2f})")
print("by chi-square of the whole table:")
for r in sorted(res, reverse=True)[:8]: print(f"   z {r[0]:+5.2f}  {r[2]}  (n {r[3]})")
print("by the zero cell (value 0: even-sum words / all):")
for r in sorted(res, key=lambda r: -abs(r[1]))[:10]: print(f"   z {r[1]:+5.2f}  {r[2]}: {r[4]} even of {r[5]}")
