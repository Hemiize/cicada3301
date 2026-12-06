"""Is the order of word lengths in the unsolved text different from the solved LP text?
Statistic: lag-1 correlation and chi-square of the (len_i, len_i+1) table (lengths capped at 8),
each against its own shuffles.  Null for 'same author, same style': block bootstrap of the solved
word-length sequence to 2,896 words, optionally with 11.5 % null runes added to the words."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S, RECIPES
import words2

def lens_of(ks):
    out = []
    for k in ks:
        out += [b - a for a, b in words2.word_spans2(S[k])]
    return np.array(out)

def stats(L, rng, nshuf=300):
    Lc = np.minimum(L, 8)
    def chi(x):
        t = np.zeros((9, 9)); np.add.at(t, (x[:-1], x[1:]), 1)
        e = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / t.sum()
        m = e > 0
        return ((t - e) ** 2 / np.where(m, e, 1))[m].sum()
    r = np.corrcoef(L[:-1], L[1:])[0, 1]
    c = chi(Lc)
    sh = np.array([chi(rng.permutation(Lc)) for _ in range(nshuf)])
    return r, c, (c - sh.mean()) / sh.std()

rng = np.random.default_rng(11)
U = lens_of(range(7, 16))
solved_ks = [k for k in range(len(S)) if k not in range(7, 16)]
V = lens_of(solved_ks)
print(f"unsolved: {len(U)} words, r = %.3f, chi2 = %.1f, z vs shuffles = %.1f" % stats(U, rng))
print(f"solved:   {len(V)} words, r = %.3f, chi2 = %.1f, z vs shuffles = %.1f" % stats(V, rng))
for q in (0.0, 0.115):
    res = []
    for _ in range(200):
        seq = []
        while len(seq) < len(U):
            a = rng.integers(0, len(V) - 60); seq += V[a:a + 60].tolist()
        x = np.array(seq[:len(U)])
        if q:
            x = x + rng.binomial(x, q / (1 - q))
        res.append(stats(x, rng, 60))
    res = np.array(res)
    print(f"solved style at 2,896 words, null rate {q}: r = {res[:,0].mean():.3f} +- {res[:,0].std():.3f}; z of chi2 = {res[:,2].mean():.1f} +- {res[:,2].std():.1f}; share with z <= unsolved value: {(res[:,2] <= stats(U, rng)[2]).mean():.3f}; share with r >= unsolved r: {(res[:,0] >= -0.015).mean():.3f}")
