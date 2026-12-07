"""Checks of claims collected from outside sources (wiki, forum, cicada-ioc) on our own index.
(1) affine law inside words at lag 6: c_i = 24 - 2 c_(i-6) mod 29; all 812 maps c_i = a c_(i-d) + b
    at lags 1..8, with the null of words permuted among slots of the same parity and length.
(2) repeated runs of five or more runes in the stream, with positions.
(3) doubles by rune, triples.
(4) what follows the two D-J-U B-E-I."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
N = 29
Ly = CK.layout(); c = Ly["c"].astype(int); n = len(c); w = Ly["w"]; sec = Ly["sec"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L); ws = np.add.reduceat(c, first); beta = ws % 2
pos = np.arange(n) - first[wi]
print(f"runes {n}, words {nw}")
rng = np.random.default_rng(7)
groups = {}
for q in range(nw): groups.setdefault((beta[q], L[q]), []).append(q)
groups = [np.array(g) for g in groups.values()]


def tab(cc, wii, d):
    i = np.arange(d, len(cc)); m = wii[i] == wii[i - d]; i = i[m]
    T = np.zeros((N, N), int); np.add.at(T, (cc[i - d], cc[i]), 1); return T, i


A = np.arange(1, N)[:, None, None]; B = np.arange(N)[None, :, None]; Xs = np.arange(N)[None, None, :]
Y = (A * Xs + B) % N   # [a-1, b, x] -> y


def affine(T):
    return T[Xs.repeat(N - 1, 0).repeat(N, 1), Y].sum(2)   # counts for each (a, b)


for d in range(1, 9):
    T, i = tab(c, wi, d); S = affine(T); tot = T.sum()
    k = np.unravel_index(np.argmax(S), S.shape)
    print(f"lag {d}: {tot} in-word pairs; best affine map a = {k[0] + 1}, b = {k[1]}: {S[k]} (expected {tot / N:.1f}, z {(S[k] - tot / N) / np.sqrt(tot / N * 28 / 29):+.2f}); a = 27, b = 24: {S[26, 24]} (z {(S[26, 24] - tot / N) / np.sqrt(tot / N * 28 / 29):+.2f}); a = 1, b = 0 (equal): {S[0, 0]}")
T, i = tab(c, wi, 6); hit = (c[i] + 2 * c[i - 6]) % N == 24
print(f"lag 6 law by parity of the word sum: even {hit[beta[wi[i]] == 0].sum()} of {(beta[wi[i]] == 0).sum()}, odd {hit[beta[wi[i]] == 1].sum()} of {(beta[wi[i]] == 1).sum()}")
print("   by place of the later rune: " + ", ".join(f"{p}: {hit[pos[i] == p].sum()}/{(pos[i] == p).sum()}" for p in range(6, 13)))
print("   by section: " + ", ".join(f"{s}: {hit[sec[i] == s].sum()}/{(sec[i] == s).sum()}" for s in np.unique(sec)))
pr = np.bincount(c[i - 6][hit] * N + c[i][hit], minlength=N * N); top = np.argsort(-pr)[:8]
print("   commonest pairs: " + ", ".join(f"{lp.LAT[t // N]}..{lp.LAT[t % N]} x{pr[t]}" for t in top))
# null: largest of 812 x 8 lags under permutation
mx = []; at6 = []
for _ in range(300):
    p = np.arange(nw)
    for g in groups: p[g] = g[rng.permutation(len(g))]
    cc = np.concatenate([c[first[q]:first[q] + L[q]] for q in p]); best = 0
    for d in range(1, 9):
        T, _i = tab(cc, wi, d); S = affine(T); S[0, 0] = 0; tot = T.sum(); z = (S - tot / N) / np.sqrt(tot / N * 28 / 29); best = max(best, z.max())
        if d == 6: at6.append(S[26, 24])
    mx.append(best)
mx = np.array(mx); at6 = np.array(at6)
print(f"null (300 permutations): largest z over 8 lags x 811 maps {mx.mean():.2f} +- {mx.std():.2f}, max {mx.max():.2f}; the lag-6 law itself {at6.mean():.1f} +- {at6.std():.1f}")
# (2) repeated runs
seen = {}
for k in range(n - 4): seen.setdefault(tuple(c[k:k + 5]), []).append(k)
print("repeated runs of five runes:")
for key, v in seen.items():
    if len(v) > 1:
        ext = 5
        while v[0] + ext < n and v[1] + ext < n and c[v[0] + ext] == c[v[1] + ext]: ext += 1
        print("   " + "-".join(lp.LAT[x] for x in c[v[0]:v[0] + ext]) + f" at runes {v} (words {[int(wi[x]) for x in v]}, sections {[int(sec[x]) for x in v]}), gap {v[1] - v[0]}, next runes " + " / ".join(lp.LAT[c[x + ext]] if x + ext < n else "END" for x in v))
e5 = (n - 4) * (n - 5) / 2 / N ** 5
print(f"   expected repeated five-runs by chance {e5:.1f}")
for k in (3, 4):
    cnt = {}
    for q in range(n - k + 1): cnt[tuple(c[q:q + k])] = cnt.get(tuple(c[q:q + k]), 0) + 1
    rep = sum(v * (v - 1) // 2 for v in cnt.values()); print(f"   repeated {k}-run pairs {rep}, flat chance {(n - k + 1) * (n - k) / 2 / N ** k:.1f}")
# (3) doubles
dd = np.flatnonzero(c[1:] == c[:-1]); by = np.bincount(c[dd], minlength=N)
print(f"doubles {len(dd)}: " + ", ".join(f"{lp.LAT[r]} {by[r]}" for r in range(N)))
tr = np.flatnonzero((c[2:] == c[1:-1]) & (c[1:-1] == c[:-2])); print("triples: " + ", ".join(f"{lp.LAT[c[t]]} at rune {t} (word {wi[t]}, section {sec[t]})" for t in tr))
print("doubles in order: " + " ".join(lp.LAT[c[x]] for x in dd))
print("doubles per section: " + ", ".join(f"{s}: {(sec[dd] == s).sum()} of {(sec == s).sum()} ({(sec == s).sum() / N:.0f} by chance)" for s in np.unique(sec)))
gaps = np.diff(dd); print(f"gaps between doubles: mean {gaps.mean():.1f}, sd {gaps.std():.1f} (geometric would have sd about the mean), longest {gaps.max()}, shortest {gaps.min()}")
