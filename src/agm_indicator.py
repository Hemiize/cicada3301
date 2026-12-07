"""Indicator self-keying: if a visible rune of the word (first rune, last rune) selected the key of the
other places, words with the same indicator would coincide at the same places anywhere in the text.
For all pairs of words of one parity class (global, any distance), the same-place equal-rune rate at the
non-indicator places, in pairs with equal indicator vs. all pairs; same for equal length (all places) and
(indicator, length).  Null: surrogate texts (random runes, same lengths and parities, no doubles), 100x.
Planted control: English words under a key chosen by the first cipher rune (first letter left as is, the
other places shifted by a key that depends on it), mixed 50/50 with random words."""
import sys, os; sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cumsum_key as CK
from words2 import text_words, plain_spell
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L)
beta = np.add.reduceat(c, first) % 2; rng = np.random.default_rng(47)
M = 15; PAD = -1
def build(wl):
    X = np.full((len(wl), M), PAD)
    for k, x in enumerate(wl): X[k, :min(len(x), M)] = x[:M]
    return X
def rates(wl):
    X = build(wl); Ls = np.array([len(x) for x in wl]); n = len(wl)
    last = np.array([x[-1] for x in wl]); fr = X[:, 0]
    out = {}
    # pairwise via per-place one-hot counts: equal pairs at place p among a group = sum_v C(n_v,2)
    def eqpairs(sel_groups, places):
        e = t = 0
        for g in sel_groups:
            if len(g) < 2: continue
            for p in places:
                v = X[g, p]; v = v[v != PAD]
                if len(v) < 2: continue
                h = np.bincount(v, minlength=29); e += (h * (h - 1) // 2).sum(); t += len(v) * (len(v) - 1) // 2
        return e, t
    allg = [np.arange(n)]
    grp = lambda key: [np.flatnonzero(key == k) for k in np.unique(key)]
    out["first rune, places 1-5"] = (eqpairs(grp(fr), range(1, 6)), eqpairs(allg, range(1, 6)))
    out["last rune, places 0-4"] = (eqpairs(grp(last * 100 + 0), range(0, 5)), eqpairs(allg, range(0, 5)))
    out["length, places 0-5"] = (eqpairs(grp(Ls), range(0, 6)), eqpairs(allg, range(0, 6)))
    out["first rune+length, places 1-5"] = (eqpairs(grp(fr * 100 + Ls), range(1, 6)), eqpairs(allg, range(1, 6)))
    out["first two runes, places 2-6"] = (eqpairs(grp(fr * 100 + X[:, 1]), range(2, 7)), eqpairs(allg, range(2, 7)))
    return {k: (a[0] / max(a[1], 1), b[0] / max(b[1], 1), a[1]) for k, (a, b) in out.items()}
def surrogate(wl):
    out = []
    for x in wl:
        while True:
            y = rng.integers(0, 29, len(x))
            if y.sum() % 2 == x.sum() % 2 and not (y[1:] == y[:-1]).any(): break
        out.append(y)
    return out
def report(label, wl, nsur=100):
    r = rates(wl); S = [rates(surrogate(wl)) for _ in range(nsur)]
    print(f"== {label}")
    for k in r:
        ratio = r[k][0] / r[k][1]; nr = np.array([s[k][0] / s[k][1] for s in S])
        print(f"   {k:32s} equal-indicator rate {100*r[k][0]:.3f} % (pairs {r[k][2]}), all pairs {100*r[k][1]:.3f} %, ratio {ratio:.3f}; surrogates {nr.mean():.3f} ± {nr.std():.3f}; z {(ratio - nr.mean())/nr.std():+.2f}")
    sys.stdout.flush()
words = [c[first[i]:first[i] + L[i]] for i in range(nw)]
report("odd-sum words", [x for x, b in zip(words, beta) if b == 1])
report("even-sum words", [x for x, b in zip(words, beta) if b == 0])
tw = [np.array(plain_spell(x)) for x in text_words("data/texts/emerson_essays1.txt")]; tw = [x for x in tw if 0 < len(x) <= M]
KEY = rng.integers(0, 29, (29, M))
ctrl = []
for x in [tw[i] for i in rng.integers(0, len(tw), 725)]:
    y = x.copy(); y[1:] = (x[1:] + KEY[x[0], 1:len(x)]) % 29; ctrl.append(y)
ctrl += surrogate([tw[i] for i in rng.integers(0, len(tw), 725)])
ctrl = [ctrl[i] for i in rng.permutation(len(ctrl))]
report("control: first rune selects the key (half the words), half random", ctrl, 60)
