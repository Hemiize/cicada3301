"""The law c_i = 24 - 2 c_(i-6) mod 29 inside words (outside source: cicada-ioc; 80 of 1,290 on
our index).  (1) proper null for 'best of 811 affine maps at lags 1..8': runes shuffled inside
each word, and flat random runes without doubles.  (2) is it one value of c_i + 2 c_(i-6) or the
whole distribution?  (3) spread over the earlier rune.  (4) relation to the five-apart echo and
to word-sum parity, word length, place.  (5) the same law across word breaks.  (6) composition:
lag 12 with g(g(x)), lag 11 with g and the echo, lag 1."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
N = 29
Ly = CK.layout(); c = Ly["c"].astype(int); n = len(c); w = Ly["w"]; sec = Ly["sec"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L); ws = np.add.reduceat(c, first); beta = ws % 2
pos = np.arange(n) - first[wi]
rng = np.random.default_rng(11)
A = np.arange(1, N)[:, None, None]; B = np.arange(N)[None, :, None]; Xs = np.arange(N)[None, None, :]
Y = (A * Xs + B) % N; XI = np.broadcast_to(Xs, Y.shape)
IDX = {d: (lambda i: i[wi[i] == wi[i - d]])(np.arange(d, n)) for d in range(1, 13)}


def zmax(cc, lags=range(1, 9)):
    best = -9; arg = None
    for d in lags:
        i = IDX[d]; T = np.zeros((N, N)); np.add.at(T, (cc[i - d], cc[i]), 1); S = T[XI, Y].sum(2); tot = len(i)
        z = (S - tot / N) / np.sqrt(tot / N * 28 / 29); z[0, 0] = -9
        if d == 1: z[0, 0] = -9
        k = np.unravel_index(np.argmax(z), z.shape)
        if z[k] > best: best = z[k]; arg = (d, k[0] + 1, k[1], int(S[k]))
    return best, arg


real = zmax(c); print(f"real text: largest z {real[0]:+.2f} at lag {real[1][0]}, c_i = {real[1][1]} c + {real[1][2]} ({real[1][3]} pairs)")
nul = []
for _ in range(2000):
    cc = c.copy()
    for q in range(nw): cc[first[q]:first[q] + L[q]] = rng.permutation(c[first[q]:first[q] + L[q]])
    nul.append(zmax(cc)[0])
nul = np.array(nul); print(f"null A (runes shuffled inside each word, 2,000): largest z {nul.mean():.2f} +- {nul.std():.2f}, max {nul.max():.2f}, share >= real {np.mean(nul >= real[0]):.4f}")
nul = []
for _ in range(2000):
    cc = rng.integers(0, N, n)
    for k in range(1, n):
        while cc[k] == cc[k - 1]: cc[k] = rng.integers(0, N)
    nul.append(zmax(cc)[0])
nul = np.array(nul); print(f"null B (random runes without doubles, 2,000): largest z {nul.mean():.2f} +- {nul.std():.2f}, max {nul.max():.2f}, share >= real {np.mean(nul >= real[0]):.4f}")
i = IDX[6]; v = (c[i] + 2 * c[i - 6]) % N; cnt = np.bincount(v, minlength=N); e = len(i) / N
print(f"(2) values of c_i + 2 c_(i-6): " + " ".join(f"{k}:{cnt[k]}" for k in range(N)) + f"; chi-square without the value 24: {((np.delete(cnt, 24) - (len(i) - cnt[24]) / 28) ** 2 / ((len(i) - cnt[24]) / 28)).sum():.1f} on 27")
hit = v == 24
bx = np.bincount(c[i - 6][hit], minlength=N); ax = np.bincount(c[i - 6], minlength=N)
print("(3) hits by the earlier rune (hits/pairs): " + " ".join(f"{lp.LAT[r]}:{bx[r]}/{ax[r]}" for r in range(N)))
print(f"    earlier runes with at least one hit {int((bx > 0).sum())} of 29; chi-square of hits over the earlier rune {((bx - hit.sum() * ax / ax.sum()) ** 2 / (hit.sum() * ax / ax.sum())).sum():.1f} on 28")
eq5 = c[i] == c[i - 5]; print(f"(4) of the {hit.sum()} hits, {int((hit & eq5).sum())} also have c_i = c_(i-5) (all pairs: {int(eq5.sum())} of {len(i)}); hits with c_(i-1) = c_(i-6): {int((hit & (c[i - 1] == c[i - 6])).sum())}")
Lw = L[wi[i]]
print("    by word length: " + ", ".join(f"{l}: {hit[Lw == l].sum()}/{(Lw == l).sum()}" for l in range(7, 15)))
print(f"    by word-sum parity: even {hit[beta[wi[i]] == 0].sum()}/{(beta[wi[i]] == 0).sum()}, odd {hit[beta[wi[i]] == 1].sum()}/{(beta[wi[i]] == 1).sum()}")
wh = np.bincount(wi[i][hit], minlength=nw); print(f"    words with 1 / 2 / 3+ hits: {(wh == 1).sum()} / {(wh == 2).sum()} / {(wh >= 3).sum()}")
has5 = np.zeros(nw, bool); j = IDX[5]; has5[wi[j][c[j] == c[j - 5]]] = True
long7 = L >= 7; print(f"    words of 7+ runes: {long7.sum()}; with a lag-6 hit {(wh[long7] > 0).sum()}; with a five-apart echo {has5[long7].sum()}; with both {((wh > 0) & has5 & long7).sum()} (independent: {(wh[long7] > 0).sum() * has5[long7].sum() / long7.sum():.1f})")
k = np.arange(6, n); cross = wi[k] != wi[k - 6]; vv = (c[k] + 2 * c[k - 6]) % N == 24
print(f"(5) across word breaks: {vv[cross].sum()} of {cross.sum()} ({cross.sum() / N:.1f} by chance); one break between {vv[wi[k] - wi[k - 6] == 1].sum()}/{(wi[k] - wi[k - 6] == 1).sum()}")
for d, a, b, nm in ((12, 4, 5, "g(g(x)) = 4x + 5 at lag 12"), (11, 27, 24, "g at lag 11"), (12, 27, 24, "g at lag 12"), (7, 27, 24, "g at lag 7"), (1, 27, 24, "g at lag 1"), (3, 27, 24, "g at lag 3"), (2, 27, 24, "g at lag 2")):
    q = IDX[d]; h = (c[q] - a * c[q - d] - b) % N == 0; print(f"(6) {nm}: {h.sum()} of {len(q)} ({len(q) / N:.1f} by chance)")
# inverse direction and general multiplier at lag 6: z for every (a, b)
T = np.zeros((N, N)); np.add.at(T, (c[i - 6], c[i]), 1); S = T[XI, Y].sum(2); z = (S - e) / np.sqrt(e * 28 / 29); o = np.argsort(-z.ravel())[:6]
print("    lag 6, best maps: " + ", ".join(f"a={q // N + 1} b={q % N}: {int(S.ravel()[q])} (z {z.ravel()[q]:+.2f})" for q in o))
print("hit list (word number, parity, word, places):")
for q in i[hit][:80]:
    wq = wi[q]; print(f"   {wq:5d} {'even' if beta[wq] == 0 else 'odd '} sec {sec[q]:2d}  " + "-".join(lp.LAT[x] for x in c[first[wq]:first[wq] + L[wq]]) + f"   places {pos[q] - 6},{pos[q]}: {lp.LAT[c[q - 6]]}..{lp.LAT[c[q]]}")
