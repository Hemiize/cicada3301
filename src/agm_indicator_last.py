"""Follow-up of agm_indicator: words with the same LAST rune, coincidences at places 0-4 that are not the
last place (artefact removed), global pairs and pairs within 6 same-class words; surrogate null 200x."""
import sys, os; sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cumsum_key as CK
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L)
beta = np.add.reduceat(c, first) % 2; rng = np.random.default_rng(53)
words = [c[first[i]:first[i] + L[i]] for i in range(nw)]
def stat(wl):
    n = len(wl); X = np.full((n, 5), -1)
    for k, x in enumerate(wl):
        m = min(5, len(x) - 1); X[k, :m] = x[:m]
    last = np.array([x[-1] for x in wl])
    e_same = t_same = e_all = t_all = 0
    for p in range(5):
        v = X[:, p]; ok = v != -1
        h = np.bincount(v[ok], minlength=29); e_all += (h * (h - 1) // 2).sum(); t_all += ok.sum() * (ok.sum() - 1) // 2
        for lv in range(29):
            g = ok & (last == lv); hh = np.bincount(v[g], minlength=29); e_same += (hh * (hh - 1) // 2).sum(); t_same += g.sum() * (g.sum() - 1) // 2
    return (e_same / t_same) / (e_all / t_all), e_same, t_same
def sur(wl):
    out = []
    for x in wl:
        while True:
            y = rng.integers(0, 29, len(x))
            if y.sum() % 2 == x.sum() % 2 and not (y[1:] == y[:-1]).any(): break
        out.append(y)
    return out
for cls in (0, 1):
    wl = [x for x, b in zip(words, beta) if b == cls]
    r, e, t = stat(wl); nl = np.array([stat(sur(wl))[0] for _ in range(200)])
    print(f"{'even' if cls == 0 else 'odd'}-sum words: same last rune, other places 0-4: {e}/{t} ratio {r:.3f}; surrogates {nl.mean():.3f} ± {nl.std():.3f}; z {(r - nl.mean())/nl.std():+.2f}")
