"""Which pairs of nearby even-sum words share runes at the same place?  All same-place pairs of
even-sum words k = 1..6 apart (counted in even-sum words); the equal flag against coordinates of
the pair, reduced mod m.  z = chi-square of the table standardised; null = words permuted among
even-sum slots of the same length (300 times), which keeps every coordinate of every pair.
Also: the differences c_a - c_b mod 29 by k (a key that steps from word to word would lift a
difference other than 0), and the number of matching places per pair of words."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]; sec = Ly["sec"]; cl = Ly["cl"]; ln = Ly["ln"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L); ws = np.add.reduceat(c, first); beta = ws % 2
wsec = sec[first]; wcl = wsec * 10000 + cl[first]
M = 14; PAD = -1; K = 6
X = np.full((nw, M), PAD)
for k in range(nw): X[k, :min(L[k], M)] = c[first[k]:first[k] + min(L[k], M)]
ev = np.flatnonzero(beta == 0); Y = X[ev]; Ls = L[ev]; ne = len(ev)
estart = np.r_[0, np.cumsum(Ls)[:-1]]                    # rune index in the stream of even-sum words
_, clid = np.unique(wcl, return_inverse=True); firstw = np.r_[0, np.flatnonzero(np.diff(clid)) + 1]; pos_in_cl = np.arange(nw) - firstw[clid]
I = []; J = []; P = []; KK = []
for k in range(1, K + 1):
    for p in range(M):
        ok = np.flatnonzero((Y[:-k, p] != PAD) & (Y[k:, p] != PAD)); I.append(ok); J.append(ok + k); P.append(np.full(len(ok), p)); KK.append(np.full(len(ok), k))
I = np.concatenate(I); J = np.concatenate(J); P = np.concatenate(P); KK = np.concatenate(KK); n = len(I)
wiI = ev[I]; wjJ = ev[J]
coords = {"k": KK, "place": np.minimum(P, 6), "distance in words of the text": np.minimum(wjJ - wiI, 16), "odd-sum words between": np.minimum(wjJ - wiI - KK, 10),
          "same sentence": (wcl[wiI] == wcl[wjJ]).astype(int), "same length": (Ls[I] == Ls[J]).astype(int), "length difference": np.minimum(np.abs(Ls[I] - Ls[J]), 6),
          "length of the earlier word": np.minimum(Ls[I], 9), "length of the later word": np.minimum(Ls[J], 9), "earlier word first in its sentence": (pos_in_cl[wiI] == 0).astype(int),
          "later word first in its sentence": (pos_in_cl[wjJ] == 0).astype(int)}
for m in list(range(2, 13)) + [29]:
    coords[f"runes between the word starts mod {m}"] = (first[wjJ] - first[wiI]) % m
    coords[f"runes between the word starts, even-sum words only, mod {m}"] = (estart[J] - estart[I]) % m
    coords[f"runes between the words (end to start) mod {m}"] = (first[wjJ] - first[wiI] - Ls[I]) % m
    coords[f"sum of the two lengths mod {m}"] = (Ls[I] + Ls[J]) % m
    coords[f"difference of the two lengths mod {m}"] = (Ls[J] - Ls[I]) % m
    coords[f"distance in words mod {m}"] = (wjJ - wiI) % m
    coords[f"place in sentence of the earlier word mod {m}"] = pos_in_cl[wiI] % m
    coords[f"difference of places in the sentence mod {m}"] = (pos_in_cl[wjJ] - pos_in_cl[wiI]) % m
    coords[f"start of the earlier word mod {m}"] = first[wiI] % m
    coords[f"number of the earlier word mod {m}"] = wiI % m
    coords[f"even-sum number of the earlier word mod {m}"] = I % m
def zs(eq):
    out = {}; r = eq.mean()
    for nm, C in coords.items():
        N = np.bincount(C); E = np.bincount(C, weights=eq); s = N > 0
        chi = ((E[s] - N[s] * r) ** 2 / (N[s] * r * (1 - r))).sum(); df = s.sum() - 1
        out[nm] = (chi - df) / (2 * df) ** .5
    return out
eq = (Y[I, P] == Y[J, P]).astype(float)
real = zs(eq); print(f"{n} same-place pairs, {int(eq.sum())} equal ({100 * eq.mean():.2f} %); {len(coords)} coordinates")
rng = np.random.default_rng(6); nullmax = []; nullall = []
for _ in range(300):
    Z = Y.copy()
    for l in np.unique(Ls):
        ix = np.flatnonzero(Ls == l); Z[ix] = Y[rng.permutation(ix)]
    z = zs((Z[I, P] == Z[J, P]).astype(float)); nullmax.append(max(z.values())); nullall.append(list(z.values()))
nullmax = np.array(nullmax); print(f"null: largest z per permutation {nullmax.mean():.2f} ± {nullmax.std():.2f} (largest {nullmax.max():.2f})")
for nm, z in sorted(real.items(), key=lambda t: -t[1])[:14]:
    C = coords[nm]; N = np.bincount(C); E = np.bincount(C, weights=eq)
    cells = "  ".join(f"[{v}] {int(E[v])}/{int(N[v])}={100 * E[v] / N[v]:.1f}" for v in range(len(N)) if N[v] > 0) if len(N) <= 17 else ""
    print(f"   z {z:+.2f}  {nm}   {cells}")
print("plain tables:")
for nm in ("k", "place", "distance in words of the text", "odd-sum words between", "same sentence", "same length", "length difference", "length of the earlier word", "length of the later word", "earlier word first in its sentence", "later word first in its sentence"):
    C = coords[nm]; N = np.bincount(C); E = np.bincount(C, weights=eq)
    print(f"   {nm} (z {real[nm]:+.2f}): " + "  ".join(f"[{v}] {int(E[v])}/{int(N[v])}={100 * E[v] / N[v]:.2f}" for v in range(len(N)) if N[v] > 0))
# differences by k
print("differences c(later) - c(earlier) mod 29 at the same place, by k: chi-square over the 28 non-zero differences (28 expected), largest cell")
for k in range(1, K + 1):
    s = KK == k; d = (Y[J[s], P[s]] - Y[I[s], P[s]]) % 29; h = np.bincount(d, minlength=29); ex = h[1:].sum() / 28
    chi = ((h[1:] - ex) ** 2 / ex).sum(); t = int(h[1:].argmax()) + 1
    print(f"   k = {k}: zero {h[0]} (flat {s.sum() / 29:.0f}); chi-square of the rest {chi:.1f}; largest non-zero difference {t}: {h[t]} against {ex:.0f}")
d = (Y[J, P] - Y[I, P]) % 29; h = np.bincount(d, minlength=29); ex = h[1:].sum() / 28
print(f"   all k: zero {h[0]}; chi-square of the rest {((h[1:] - ex) ** 2 / ex).sum():.1f}; cells: " + " ".join(str(v) for v in h))
# matches per pair of words
pairid = I * 10 + KK; u, inv = np.unique(pairid, return_inverse=True); mt = np.bincount(inv, weights=eq).astype(int); npl = np.bincount(inv)
hist = np.bincount(mt, minlength=5)
nh = []
for _ in range(300):
    Z = Y.copy()
    for l in np.unique(Ls):
        ix = np.flatnonzero(Ls == l); Z[ix] = Y[rng.permutation(ix)]
    nh.append(np.bincount(np.bincount(inv, weights=(Z[I, P] == Z[J, P]).astype(float)).astype(int), minlength=6)[:6])
nh = np.array(nh)
print("pairs of words by the number of places that match: " + "  ".join(f"{v}: {hist[v]} ({nh[:, v].mean():.1f} ± {nh[:, v].std():.1f})" for v in range(min(len(hist), 5))))
# pairs with every place of the shorter word matching (shorter word 2+ runes)
full = (mt == npl) & (npl >= 2); print(f"pairs where every place of the shorter word (2+ runes) matches: {int(full.sum())}")
