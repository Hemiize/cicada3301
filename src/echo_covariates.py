"""Does anything visible decide where the five-apart echo holds?  If the five-cycle is used in only
part of the words (the single pairs are at about half the English rate), a coordinate of the word
might tell which.  For many coordinates x and moduli m: chi-square of the five-apart equal pairs
over the classes x mod m against the number of five-apart pairs in the class.  Null: the same
with the equal flags dealt out at random over the pairs (500 times), which gives the distribution
of the largest chi-square z over all tests."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]; j = Ly["j"].astype(int); sec = Ly["sec"]; cl = Ly["cl"]; ln = Ly["ln"]
n = len(c); wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L)
PR = np.array(lp.PRIME)
gcl = sec * 10000 + cl; _, gcl = np.unique(gcl, return_inverse=True)
gln = sec * 10000 + ln; _, gln = np.unique(gln, return_inverse=True)
def run_index(g):  # index of each rune inside its group
    out = np.zeros(n, int); st = np.r_[0, np.flatnonzero(np.diff(g)) + 1]; 
    for a, b in zip(st, np.r_[st[1:], n]): out[a:b] = np.arange(b - a)
    return out
def word_in(g):   # index of the word inside the group g (per rune)
    gw = g[first]; out = np.zeros(nw, int); k = 0
    for i in range(nw):
        k = 0 if i == 0 or gw[i] != gw[i - 1] else k + 1; out[i] = k
    return out
wsum = np.add.reduceat(c, first); wpsum = np.add.reduceat(PR[c], first)
cov = {
    "word number (text)": np.arange(nw), "word number in section": word_in(sec), "word number in sentence": word_in(gcl), "word number in line (by first rune)": word_in(gln),
    "rune index of the word start (text)": first, "rune index of the word start in section": run_index(sec)[first], "... in sentence": run_index(gcl)[first], "... in line": run_index(gln)[first],
    "word length": L, "length of the word before": np.r_[0, L[:-1]], "length of the word after": np.r_[L[1:], 0],
    "index sum of the word before": np.r_[0, wsum[:-1]], "prime sum of the word before": np.r_[0, wpsum[:-1]], "index sum of the word itself": wsum, "prime sum of the word itself": wpsum,
    "first rune of the word": c[first], "last rune of the word before": np.r_[0, c[first[1:] - 1]], "last rune of the word": c[first + L - 1],
    "sentence number": gcl[first], "line number": gln[first], "section": sec[first],
    "running prime sum of all earlier words": np.r_[0, np.cumsum(wpsum)[:-1]], "running index sum of all earlier words": np.r_[0, np.cumsum(wsum)[:-1]],
}
d = 5; same = wi[:-d] == wi[d:]; ix = np.flatnonzero(same); eq = (c[ix] == c[ix + d]); pw = wi[ix]; pj = j[ix]
print(f"{len(ix)} five-apart pairs inside words, {int(eq.sum())} equal")
tests = []
for name, x in cov.items():
    for m in list(range(2, 13)) + [28, 29]:
        tests.append((name, m, (np.asarray(x)[pw] % m).astype(int)))
for m in (2, 3, 4, 5): tests.append(("place of the first rune", m, pj % m))
tests.append(("rune value of the pair's first rune", 29, c[ix]))
def zs(flag):
    out = np.zeros(len(tests)); p = flag.mean()
    for t, (name, m, k) in enumerate(tests):
        N = np.bincount(k, minlength=m).astype(float); E = np.bincount(k, weights=flag, minlength=m)
        ok = N * p >= 3
        if ok.sum() < 2: continue
        chi = ((E[ok] - N[ok] * p) ** 2 / (N[ok] * p * (1 - p))).sum(); df = ok.sum() - 1
        out[t] = (chi - df) / (2 * df) ** .5
    return out
real = zs(eq.astype(float)); rng = np.random.default_rng(1)
nul = np.array([zs(rng.permutation(eq).astype(float)) for _ in range(500)])
print(f"{len(tests)} tests; largest z {real.max():.2f}; flags dealt at random: largest z {nul.max(1).mean():.2f} ± {nul.max(1).std():.2f}, share of deals at least as large {np.mean(nul.max(1) >= real.max()):.3f}")
for t in np.argsort(-real)[:8]:
    name, m, k = tests[t]; N = np.bincount(k, minlength=m); E = np.bincount(k, weights=eq, minlength=m)
    print(f"  z {real[t]:+.2f}  {name} mod {m}: " + " ".join(f"{int(e)}/{int(a)}" for e, a in zip(E, N)))
# planted control: echo only in words with an even prime sum of the word before
flag = (rng.random(len(ix)) < np.where(cov["prime sum of the word before"][pw] % 2 == 0, 0.085, 0.0345)).astype(float)
zc = zs(flag); t = int(zc.argmax()); print(f"control (echo only after words with an even prime sum): largest z {zc.max():.2f} at {tests[t][0]} mod {tests[t][1]}")
