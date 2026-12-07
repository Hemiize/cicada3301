"""Does a visible property of the word decide where the lag-6 law c_i = 24 - 2 c_(i-6) holds, as
the parity of the index sum does for the five-apart echo?  Coordinates of the word reduced mod
2..12, 28, 29; chi-square of hit against class; the largest is compared with random deals of the
hit flags over the pairs (3,000 deals)."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
N = 29
Ly = CK.layout(); c = Ly["c"].astype(int); n = len(c); w = Ly["w"]; sec = Ly["sec"]; ln = Ly["ln"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L); ws = np.add.reduceat(c, first)
PR = np.array(lp.PRIME); wp = np.add.reduceat(PR[c], first); pos = np.arange(n) - first[wi]
rng = np.random.default_rng(2)
i = np.arange(6, n); i = i[wi[i] == wi[i - 6]]; hit = (c[i] + 2 * c[i - 6]) % N == 24; W = wi[i]
alt = np.add.reduceat(c * np.where(pos % 2 == 0, 1, -1), first)
prevs = np.r_[0, ws[:-1]]; nexts = np.r_[ws[1:], 0]
coords = {
    "word number": W, "rune index of the word start": first[W], "place of the later rune": pos[i], "word length": L[W],
    "index sum of the word": ws[W], "index sum without the pair": ws[W] - c[i] - c[i - 6], "index sum without the later rune": ws[W] - c[i],
    "index sum without the earlier rune": ws[W] - c[i - 6], "prime sum of the word": wp[W], "alternating sum": alt[W] % 870,
    "first rune": c[first[W]], "last rune": c[first[W] + L[W] - 1], "sum of the word before": prevs[W], "sum of the word after": nexts[W],
    "length of the word before": np.r_[0, L[:-1]][W], "length of the word after": np.r_[L[1:], 0][W], "earlier rune": c[i - 6], "rune between (i-3)": c[i - 3],
    "rune before the later one": c[i - 1], "rune after the earlier one": c[i - 5], "runes before the pair in the word, summed": np.array([c[first[wi[q]]:q - 6].sum() for q in i]),
    "runes between, summed": np.array([c[q - 5:q].sum() for q in i]), "runes after, summed": np.array([c[q + 1:first[wi[q]] + L[wi[q]]].sum() for q in i]),
}
MODS = list(range(2, 13)) + [28, 29]
tests = []
for nm, v in coords.items():
    for m in MODS: tests.append((nm, m, (v % m).astype(int)))


def chi(h, cls, m):
    a = np.bincount(cls, weights=h, minlength=m); t = np.bincount(cls, minlength=m); ok = t > 0; e = t[ok] * h.mean()
    return ((a[ok] - e) ** 2 / e / (1 - h.mean())).sum(), ok.sum() - 1


from scipy.stats import chi2
res = []
for nm, m, cls in tests:
    x, df = chi(hit.astype(float), cls, m); res.append((chi2.sf(x, df), nm, m, x, df, cls))
res.sort(key=lambda r: r[0])
print(f"{len(tests)} tests on {len(i)} pairs, {hit.sum()} hits; the eight smallest P:")
for p, nm, m, x, df, cls in res[:8]:
    a = np.bincount(cls, weights=hit, minlength=m).astype(int); t = np.bincount(cls, minlength=m)
    print(f"   {nm} mod {m}: chi-square {x:.1f} on {df}, P {p:.2g}" + (";  " + " ".join(f"{k}:{a[k]}/{t[k]}" for k in range(m)) if m <= 6 else ""))
best = []
for _ in range(3000):
    h = rng.permutation(hit).astype(float); best.append(min(chi2.sf(*chi(h, cls, m)) for nm, m, cls in tests[::1]))
best = np.array(best); print(f"random deals: share whose smallest P is at most the real {res[0][0]:.2g}: {np.mean(best <= res[0][0]):.3f}")
