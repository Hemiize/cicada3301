"""Plan step P3.  Is there anything inside words beyond the two laws?  For rune pairs d = 1..8
places apart inside one word: the 29 x 29 table of (earlier rune, later rune).
(1) Row test: if the later rune depended on the earlier rune and the plaintext letter through any
    table (feedback inside the word), each row would carry the English letter counts in some
    order; statistic: coincidences inside rows (and inside columns), the cells of the two known
    laws removed (equal runes at d = 5, later = 24 - 2 x earlier at d = 6, and equal runes at d = 1).
(2) Best single rule: the largest total over any one-to-one map earlier -> later (assignment
    problem), which generalises the affine scan to all 29! maps.
(3) Difference and sum classes: coincidences of (later - m x earlier) for every multiplier m.
Null: the runes shuffled inside each word (keeps every word's runes), 300 shuffles; all words,
even-sum and odd-sum words.  Control: English words, each with five fresh random alphabets
(echo model), and English under an in-word feedback table."""
import sys, os
import numpy as np
from scipy.optimize import linear_sum_assignment
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK, agx_lib
N = 29
Ly = CK.layout(); c = Ly["c"].astype(int); n = len(c); w = Ly["w"]
rng = np.random.default_rng(6)


def prep(c, w):
    wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; beta = (np.add.reduceat(c, first) % 2)[wi]
    return wi, L, first, beta


def stats(c, wi, sel):
    out = {}
    for d in range(1, 9):
        i = np.arange(d, len(c)); i = i[(wi[i] == wi[i - d]) & sel[i]]
        a = c[i - d]; b = c[i]; T = np.zeros((N, N)); np.add.at(T, (a, b), 1)
        T0 = T.copy()
        if d in (1, 5): T0[np.arange(N), np.arange(N)] = 0
        if d == 6: T0[np.arange(N), (24 - 2 * np.arange(N)) % N] = 0
        m = T0.sum(); rows = (T0 * (T0 - 1)).sum() / max((T0.sum(1) * (T0.sum(1) - 1)).sum(), 1) * N; cols = (T0 * (T0 - 1)).sum() / max((T0.sum(0) * (T0.sum(0) - 1)).sum(), 1) * N
        r, q = linear_sum_assignment(-T0); best = T0[r, q].sum() / max(m, 1) * N
        ms = max(((np.bincount((b - mm * a) % N, minlength=N) ** 2).sum() for mm in range(N)))
        out[d] = (rows, cols, best, ms / max(len(i), 1) ** 2 * N)
    return out


def shuffle_in_words(c, first, L):
    key = rng.random(len(c)) + np.repeat(np.arange(len(L)), L); return c[np.argsort(key, kind="stable")]


def run(label, c, w, K=200):
    wi, L, first, beta = prep(c, w)
    for nm, sel in (("all words", np.ones(len(c), bool)), ("even-sum words", beta == 0), ("odd-sum words", beta == 1)):
        real = stats(c, wi, sel); nul = [stats(shuffle_in_words(c, first, L), wi, sel) for _ in range(K)]
        print(f"{label}, {nm}: z of (row coincidences | column coincidences | best one-to-one map | best multiplier class), law cells removed")
        for d in range(1, 9):
            z = [(real[d][k] - np.mean([q[d][k] for q in nul])) / np.std([q[d][k] for q in nul]) for k in range(4)]
            print(f"   d={d}: " + " | ".join(f"{v:+5.1f}" for v in z))


run("REAL", c, w)
# controls on English
toks = agx_lib.english_tokens(); toks = [t for t in toks if len(t) >= 1][:2896]
y = []; ww = []
for k, t in enumerate(toks):
    A = [rng.permutation(N) for _ in range(5)]; y += [A[j % 5][int(p)] for j, p in enumerate(t)]; ww += [k] * len(t)
run("CONTROL five fresh alphabets per word", np.array(y), np.array(ww), K=60)
Tb = np.array([rng.permutation(N) for _ in range(N)]); y = []
for k, t in enumerate(toks):
    prev = [int(rng.integers(0, N)) for _ in range(3)]
    for j, p in enumerate(t):
        v = int(Tb[prev[-3], int(p)]); y.append(v); prev.append(v)
run("CONTROL feedback: later = table[rune three back][letter]", np.array(y), np.array(ww), K=60)
