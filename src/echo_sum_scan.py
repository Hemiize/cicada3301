"""Follow-up to echo_covariates.py: the five-apart equal pairs sit in words whose other runes have
an even index sum.  Scan: value of a rune under several numberings, summed over (a) the other
runes of the word, (b) the whole word, reduced mod m = 2..60.  Chi-square of the equal pairs over
the residue classes, as z = (chi - df) / sqrt(2 df).  Null for the whole scan: equal flags dealt
at random over the five-apart pairs (300 deals, largest z of each deal)."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
n = len(c); wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]
PR = np.array(lp.PRIME); I = np.arange(29)
NUM = {"index": I, "index+1": I + 1, "prime": PR, "prime-1": PR - 1, "(prime-1)/2 (F=0)": (PR - 1) // 2, "index squared": I * I, "29-index": 29 - I, "28-index": 28 - I,
       "index of the prime mod 4 class": (PR % 4 == 1).astype(int), "odd index": I % 2, "index // 2": I // 2, "index mod 7": I % 7, "index mod 4": I % 4, "index mod 3": I % 3, "index mod 5": I % 5}
d = int(sys.argv[1]) if len(sys.argv) > 1 else 5
same = wi[:-d] == wi[d:]; ix = np.flatnonzero(same); a = c[ix]; b = c[ix + d]; eq = (a == b).astype(float); p = eq.mean()
tests = []
for nm, v in NUM.items():
    ws = np.add.reduceat(v[c], first)[wi[ix]]
    for kind, r in (("other runes", ws - v[a] - v[b]), ("whole word", ws)):
        for m in range(2, 61):
            if v.max() < 2 and m > 2: continue
            tests.append((nm, kind, m, (r % m).astype(int)))
print(f"distance {d}: {len(ix)} pairs, {int(eq.sum())} equal; {len(tests)} tests")
def zs(flag):
    out = np.zeros(len(tests))
    for t, (nm, kind, m, k) in enumerate(tests):
        N = np.bincount(k, minlength=m).astype(float); E = np.bincount(k, weights=flag, minlength=m); ok = N > 0
        chi = ((E[ok] - N[ok] * p) ** 2 / (N[ok] * p * (1 - p))).sum(); df = ok.sum() - 1
        out[t] = (chi - df) / (2 * df) ** .5 if df > 0 else 0
    return out
real = zs(eq); rng = np.random.default_rng(6)
nul = np.array([zs(rng.permutation(eq)) for _ in range(300)])
print(f"largest z {real.max():.2f}; random deals: largest z {nul.max(1).mean():.2f} ± {nul.max(1).std():.2f} (max {nul.max():.2f}); share of deals at least as large {np.mean(nul.max(1) >= real.max()):.3f}")
# per-test p from the null of the same test
pt = (nul >= real[None, :]).mean(0)
for t in np.argsort(-real)[:25]:
    nm, kind, m, k = tests[t]; N = np.bincount(k, minlength=m); E = np.bincount(k, weights=eq, minlength=m)
    line = f"  z {real[t]:+.2f}  {nm}, {kind}, mod {m}"
    if m <= 14: line += ": " + " ".join(f"{int(e)}/{int(q)}" for e, q in zip(E, N))
    print(line)
