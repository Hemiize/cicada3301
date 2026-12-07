"""English repeats a rune six places apart inside a word 6.39 % of the time; the law
c_i = g(c_(i-6)), g(x) = 24 - 2x, holds in 6.20 % of the cipher pairs.  If g ties the alphabets
of places j and j+6, powers of g might tie other places.  g fixes the rune H (index 8); its
powers are all the maps x -> a (x - 8) + 8.
(1) z for every multiplier a at lags 1..10, all / even-sum / odd-sum words, fixed point 8.
(2) is the fixed point 8 special?  For every fixed point h: the largest z over a and lags (lag 6
left out), and the number of lags whose best affine map (of all 811) has fixed point h.
Null: runes shuffled inside each word (500)."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
N = 29
Ly = CK.layout(); c = Ly["c"].astype(int); n = len(c); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L); ws = np.add.reduceat(c, first); beta = ws % 2
rng = np.random.default_rng(5)
LAGS = range(1, 11)
IDX = {d: (lambda i: i[wi[i] == wi[i - d]])(np.arange(d, n)) for d in LAGS}
inv = np.array([pow(int(a), -1, N) if a else 0 for a in range(N)])
POW = [pow(27, m, N) for m in range(28)]   # multiplier of g^m


def ztab(cc, d, sel=None):
    """Z[a-1, h]: z of the map y = a (x - h) + h; for a = 1 all h are the identity."""
    i = IDX[d]
    if sel is not None: i = i[sel[wi[i]]]
    x = cc[i - d]; y = cc[i]; tot = len(i); Z = np.zeros((N - 1, N)); S = np.zeros((N - 1, N), int)
    for a in range(1, N):
        if a == 1: S[0, :] = int((x == y).sum()); continue
        h = ((y - a * x) * inv[(1 - a) % N]) % N       # fixed point of the affine map with multiplier a through (x, y)
        S[a - 1] = np.bincount(h, minlength=N)
    Z = (S - tot / N) / np.sqrt(max(tot, 1) / N * 28 / 29)
    return Z, S, tot


print("(1) fixed point 8 (rune H); for each lag the multipliers with z >= 2.5 (m = power of g):")
for nm, sel in (("all words", None), ("even-sum", beta == 0), ("odd-sum", beta == 1)):
    for d in LAGS:
        Z, S, tot = ztab(c, d, sel); o = [(Z[a - 1, 8], a) for a in range(1, N) if Z[a - 1, 8] >= 2.5]
        print(f"   {nm:9s} lag {d:2d} ({tot:5d} pairs, chance {tot / N:6.1f}): " + ", ".join(f"a={a} (g^{POW.index(a)}): {S[a - 1, 8]} z {z:+.2f}" for z, a in sorted(o, reverse=True)))


def summary(cc):
    best_h = np.zeros(N); nlag = np.zeros(N, int); tot8 = 0
    for d in LAGS:
        Z, S, tot = ztab(cc, d); Zx = Z.copy(); Zx[0, :] = -9     # identity left out (doubles, echo)
        k = np.unravel_index(np.argmax(Zx), Zx.shape); nlag[k[1]] += 1
        if d != 6: best_h = np.maximum(best_h, Zx.max(0))
    return best_h, nlag


bh, nl = summary(c)
print("(2) best affine map of each lag has fixed point: " + ", ".join(f"{lp.LAT[h]}: {nl[h]}" for h in range(N) if nl[h]))
print("    largest z over multipliers and lags other than 6, by fixed point: " + " ".join(f"{lp.LAT[h]}:{bh[h]:.2f}" for h in range(N)))
nb = []; nn = []
for _ in range(500):
    cc = c.copy()
    for q in range(nw): cc[first[q]:first[q] + L[q]] = rng.permutation(c[first[q]:first[q] + L[q]])
    b, k = summary(cc); nb.append(b); nn.append(k.max())
nb = np.array(nb); nn = np.array(nn)
print(f"    null: largest z for one given fixed point {nb[:, 8].mean():.2f} +- {nb[:, 8].std():.2f}; share of null texts where it reaches the real {bh[8]:.2f}: {np.mean(nb[:, 8] >= bh[8]):.3f}")
print(f"    null: most lags sharing one fixed point: mean {nn.mean():.2f}; share with >= {nl.max()}: {np.mean(nn >= nl.max()):.3f}")
