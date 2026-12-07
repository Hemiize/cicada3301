"""Power check for alphabet_relation.py: the planted control at strength 0.5 was not detected
(the best assignment over noise is as heavy as the planted cells).  Here the control is run at
strengths 1.0 and 0.75 for adjacent words, and a second statistic is added: chi-square of the
off-diagonal part of the table.  Real text with the same two statistics (distance 1..5, all
words and even-even)."""
import sys, os
import numpy as np
from scipy.optimize import linear_sum_assignment
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
from words2 import plain_spell, text_words
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = 29; PAD = -1; M = 3


def run(words, label, nperm=60, seed=3):
    nw = len(words); L = np.array([len(x) for x in words]); beta = np.array([sum(x) % 2 for x in words])
    X = np.full((nw, M), PAD)
    for q in range(nw): X[q, :min(L[q], M)] = words[q][:M]
    rng = np.random.default_rng(seed)
    groups = {}
    for q in range(nw): groups.setdefault((beta[q], L[q]), []).append(q)
    groups = [np.array(g) for g in groups.values()]

    def stats(Xp):
        out = np.zeros((5, 2, 2))
        for d in range(1, 6):
            a = np.arange(nw - d); b = a + d
            for k, sel in enumerate((np.ones(len(a), bool), (beta[a] == 0) & (beta[b] == 0))):
                T = np.zeros((N, N))
                for col in range(M):
                    m = sel & (Xp[a, col] != PAD) & (Xp[b, col] != PAD); np.add.at(T, (Xp[a, col][m], Xp[b, col][m]), 1)
                off = ~np.eye(N, dtype=bool); E = np.outer(T.sum(1), T.sum(0)) / T.sum()
                out[d - 1, k, 1] = ((T - E) ** 2 / E)[off].sum()
                t = T.copy(); np.fill_diagonal(t, -1e6); r, cc = linear_sum_assignment(-t); out[d - 1, k, 0] = t[r, cc].sum()
        return out

    real = stats(X); nul = []
    for _ in range(nperm):
        p = np.arange(nw)
        for g in groups: p[g] = g[rng.permutation(len(g))]
        nul.append(stats(X[p]))
    nul = np.array(nul); z = (real - nul.mean(0)) / nul.std(0)
    print(label)
    for d in range(5):
        print(f"   distance {d + 1}: all words: assignment z {z[d, 0, 0]:+.1f}, off-diagonal chi-square z {z[d, 0, 1]:+.1f};   even-even: assignment z {z[d, 1, 0]:+.1f}, chi-square z {z[d, 1, 1]:+.1f}")


if __name__ == "__main__":
    Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
    wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]
    words = [tuple(c[first[q]:first[q] + L[q]]) for q in range(len(L))]
    pw = [tuple(plain_spell(x)) for x in text_words(os.path.join(ROOT, "data", "texts", "emerson_essays1.txt"))[4000:4000 + len(words)]]
    for strength in (1.0, 0.75, 0.5):
        rng = np.random.default_rng(8); g = rng.permutation(N); cur = [rng.permutation(N) for _ in range(5)]; cw = []
        for x in pw:
            cur = [g[a] for a in cur] if rng.random() < strength else [rng.permutation(N) for _ in range(5)]
            cw.append(tuple(int(cur[j % 5][p]) for j, p in enumerate(x)))
        run(cw, f"control, alphabets turned by a fixed map with probability {strength}")
    run(words, "unread text", nperm=200)
