"""Are the alphabets of nearby words related by one fixed map of runes (a disk turned by one
notch, a table row next to the other)?  Then runes at the same place of two nearby words would
fall on the cells (x, g(x)) of the 29 x 29 table more often than chance, for one permutation g,
whatever the alphabets are.  For each ordered parity class (EE, oE, Eo, oo, all) and each
distance d = 1..5: table of (rune of the earlier word, rune of the later word) at places 0-2
(pooled) -> best permutation by the assignment problem (diagonal excluded) -> its weight,
against the same optimisation on permuted texts (words permuted among slots of the same parity
and length; 200 permutations).  Also for additive relations: weight on each off-diagonal
"difference = s" line (28 lines), largest z.
Control: Emerson, alphabets of word n+1 = alphabets of word n turned by a fixed g with
probability 0.5, else fresh."""
import sys, os
import numpy as np
from scipy.optimize import linear_sum_assignment
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
from words2 import plain_spell, text_words
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = 29; PAD = -1; M = 3
NAMES = ("EE", "oE", "Eo", "oo", "all")


def run(words, label, nperm=200, seed=3):
    nw = len(words); L = np.array([len(x) for x in words]); beta = np.array([sum(x) % 2 for x in words])
    X = np.full((nw, M), PAD)
    for q in range(nw): X[q, :min(L[q], M)] = words[q][:M]
    rng = np.random.default_rng(seed)
    groups = {}
    for q in range(nw): groups.setdefault((beta[q], L[q]), []).append(q)
    groups = [np.array(g) for g in groups.values()]

    def tables(Xp):
        T = np.zeros((5, 5, N, N))
        for d in range(1, 6):
            a = np.arange(nw - d); b = a + d; pc = beta[a] + 2 * beta[b]
            for col in range(M):
                m = (Xp[a, col] != PAD) & (Xp[b, col] != PAD)
                np.add.at(T[d - 1], (pc[m], Xp[a, col][m], Xp[b, col][m]), 1)
            T[d - 1, 4] = T[d - 1, :4].sum(0)
        return T

    def stats(T):
        out = np.zeros((5, 5, 2))
        for d in range(5):
            for k in range(5):
                t = T[d, k].copy(); np.fill_diagonal(t, -1e6)
                r, cc = linear_sum_assignment(-t); out[d, k, 0] = t[r, cc].sum()
                lines = [sum(T[d, k][x, (x + s) % N] for x in range(N)) for s in range(1, N)]
                out[d, k, 1] = max(lines)
        return out

    real = stats(tables(X)); nul = []
    for _ in range(nperm):
        p = np.arange(nw)
        for g in groups: p[g] = g[rng.permutation(len(g))]
        nul.append(stats(tables(X[p])))
    nul = np.array(nul); mu = nul.mean(0); sd = nul.std(0)
    print(label)
    print("   best permutation (weight / permuted mean, z), then best additive line (z):")
    for d in range(5):
        print(f"   distance {d + 1}: " + "   ".join(f"{NAMES[k]} {int(real[d, k, 0])}/{mu[d, k, 0]:.0f} (z {(real[d, k, 0] - mu[d, k, 0]) / sd[d, k, 0]:+.1f}; line z {(real[d, k, 1] - mu[d, k, 1]) / sd[d, k, 1]:+.1f})" for k in range(5)))


if __name__ == "__main__":
    Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
    wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]
    words = [tuple(c[first[q]:first[q] + L[q]]) for q in range(len(L))]
    rng = np.random.default_rng(8)
    pw = [tuple(plain_spell(x)) for x in text_words(os.path.join(ROOT, "data", "texts", "emerson_essays1.txt"))[4000:4000 + len(words)]]
    g = rng.permutation(N); cur = [rng.permutation(N) for _ in range(5)]; cw = []
    for x in pw:
        cur = [g[a] for a in cur] if rng.random() < 0.5 else [rng.permutation(N) for _ in range(5)]
        cw.append(tuple(int(cur[j % 5][p]) for j, p in enumerate(x)))
    run(cw, "control (alphabets of the next word = this word's turned by a fixed map, half of the time)", nperm=60)
    run(words, "unread text")
