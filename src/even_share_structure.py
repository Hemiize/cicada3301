"""How is the sharing between nearby even-sum words built up?  Pairs of even-sum words up to
six even-sum words apart.  (a) agreement at each place 0..7 on its own; (b) agreement at places
1..4 split by whether the first runes agree; (c) number of agreeing places per pair; (d) by the
lengths of the two words.  Null: even-sum words permuted among even-sum slots of the same
length.  English reference: Emerson under one alphabet per place (every second word), same
counts."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
from words2 import text_words, plain_spell
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = 29; rng = np.random.default_rng(61); M = 8; PAD = -1; K = 6
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L); ws = np.add.reduceat(c, first); beta = ws % 2


def mat(words):
    X = np.full((len(words), M), PAD)
    for k, x in enumerate(words): X[k, :min(len(x), M)] = x[:M]
    return X


def stats(Y):
    out = {}
    eq = []; ok = []
    for k in range(1, K + 1):
        a, b = Y[:-k], Y[k:]; o = (a != PAD) & (b != PAD); eq.append((a == b) & o); ok.append(o)
    eq = np.concatenate(eq); ok = np.concatenate(ok)
    for p in range(M): out[f"place {p}"] = eq[:, p].sum()
    f = eq[:, 0]
    out["places 1-4, first runes equal"] = eq[f][:, 1:5].sum(); out["   (pairs of places there)"] = ok[f][:, 1:5].sum()
    out["places 1-4, first runes differ"] = eq[~f][:, 1:5].sum()
    out["place 1, first runes differ"] = eq[~f][:, 1].sum(); out["place 2, first two runes differ"] = eq[~f & ~eq[:, 1]][:, 2].sum()
    out["place 2, first rune or second rune equal"] = eq[f | eq[:, 1]][:, 2].sum()
    n = eq[:, :5].sum(1)
    for v in (1, 2, 3): out[f"pairs agreeing at {v}{'+' if v == 3 else ''} of places 0-4"] = ((n == v) if v < 3 else (n >= 3)).sum()
    return out


def run(words, label, R=400):
    Y = mat(words); Ls = np.array([len(x) for x in words]); groups = [np.flatnonzero(Ls == l) for l in np.unique(Ls)]
    real = stats(Y); nul = []
    for _ in range(R):
        perm = np.arange(len(Y))
        for g in groups: perm[g] = g[rng.permutation(len(g))]
        nul.append(stats(Y[perm]))
    print(label)
    for k in real:
        v = np.array([x[k] for x in nul]); print(f"   {k:44s} {int(real[k]):6d}   permuted {v.mean():8.1f} +- {v.std():5.1f}   z {(real[k] - v.mean()) / max(v.std(), 1e-9):+.2f}   ratio {real[k] / max(v.mean(), 1e-9):.2f}")


if __name__ == "__main__":
    words = [c[first[k]:first[k] + L[k]] for k in range(nw)]
    run([words[k] for k in range(nw) if beta[k] == 0], "unread text, even-sum words")
    run([words[k] for k in range(nw) if beta[k] == 1], "unread text, odd-sum words")
    pt = [np.array(plain_spell(wd)) for wd in text_words(os.path.join(ROOT, "data", "texts", "emerson_essays1.txt"))[5000:5000 + 2 * 1446]][::2]
    al = [rng.permutation(N) for _ in range(M)]
    run([np.array([al[j][v] for j, v in enumerate(x[:M])]) for x in pt], "Emerson, every second word, one alphabet per place (ratios show what plain text under one key looks like)", R=100)
