"""Do words with an even index sum share alphabets with other even-sum words nearby?
Coincidences of runes at the same place of two words, as a function of the distance between the
words: g = distance in words of the text (both words even), k = distance counted in even-sum
words only.  Baseline: the same kind of pairs 20 to 200 steps apart.  The same for odd-sum words
and for mixed pairs.  Usage: even_word_depth.py [maxg]"""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]; sec = Ly["sec"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L); ws = np.add.reduceat(c, first); beta = ws % 2
M = 14; PAD = -1
X = np.full((nw, M), PAD)
for k in range(nw): X[k, :min(L[k], M)] = c[first[k]:first[k] + min(L[k], M)]
G = int(sys.argv[1]) if len(sys.argv) > 1 else 400
def prof(Y, mask_a=None, mask_b=None, G=G):
    e = np.zeros(G + 1); N = np.zeros(G + 1)
    for g in range(1, G + 1):
        a, b = Y[:-g], Y[g:]; ok = (a != PAD) & (b != PAD)
        if mask_a is not None: ok &= (mask_a[:-g] & mask_b[g:])[:, None]
        e[g] = ((a == b) & ok).sum(); N[g] = ok.sum()
    return e, N
def report(nm, e, N):
    base = e[20:201].sum() / N[20:201].sum(); z = (e[1:] - N[1:] * base) / np.sqrt(N[1:] * base * (1 - base))
    print(f"{nm}: baseline {100 * base:.3f} %")
    print("   g = 1..12: " + "  ".join(f"{100 * e[g] / N[g]:.2f} ({z[g - 1]:+.1f})" for g in range(1, 13)))
    top = np.argsort(-z)[:10]; print(f"   largest z up to g = {G}: " + ", ".join(f"g={t + 1}: {z[t]:+.1f}" for t in top) + f";   sd of z over g > 20: {z[20:].std():.2f}")
    for lo, hi in ((1, 3), (1, 6), (1, 10), (11, 20)):
        ee = e[lo:hi + 1].sum(); NN = N[lo:hi + 1].sum(); print(f"   pooled g = {lo}..{hi}: {int(ee)}/{int(NN)} = {100 * ee / NN:.2f} %, z {(ee - NN * base) / (NN * base * (1 - base)) ** .5:+.1f}")
    return z
ev = beta == 0
ze = report("even-sum words, distance counted in even-sum words", *prof(X[ev]))
zo = report("odd-sum words, distance counted in odd-sum words", *prof(X[~ev]))
report("both even, distance in words of the text", *prof(X, ev, ev))
report("both odd, distance in words of the text", *prof(X, ~ev, ~ev))
report("even then odd, distance in words of the text", *prof(X, ev, ~ev))
report("odd then even, distance in words of the text", *prof(X, ~ev, ev))
report("all words, distance in words of the text", *prof(X))
# control for structure: the same statistic after the runes of every word are replaced by random runes with the same parity pattern (keeps every word's parity)
rng = np.random.default_rng(8); EV = np.arange(0, 29, 2); OD = np.arange(1, 29, 2); zs = []
for _ in range(20):
    Xr = X.copy(); m = X != PAD; par = X[m] % 2
    Xr[m] = np.where(par == 0, rng.choice(EV, m.sum()), rng.choice(OD, m.sum()))
    e, N = prof(Xr[ev], G=30); base = e[20:31].sum() / N[20:31].sum(); ee = e[1:4].sum(); NN = N[1:4].sum()
    zs.append((ee - NN * base) / (NN * base * (1 - base)) ** .5)
print(f"structure control (random runes with every rune's parity kept, even-sum words, pooled k = 1..3, 20 times): z {np.mean(zs):+.2f} ± {np.std(zs):.2f}")
