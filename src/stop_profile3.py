"""Is there ANY order information in the word lengths of sections 7-15?
Chi-square of the table (length of word i) x (length of word i+L), lengths capped at 8, against
independence, lags 1-4, inside clauses.  Unsolved text, solved pages, and Emerson cut into samples
of the unsolved size (2,896 words)."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stop_profile2 import clauses_lp, clauses_text
from words2 import plain_spell, rune_spell
K = 8


def chi(clauses, L):
    t = np.zeros((K, K))
    for c in clauses:
        for i in range(len(c) - L):
            t[min(c[i], K) - 1, min(c[i + L], K) - 1] += 1
    e = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / t.sum(); m = e > 0
    x = ((t[m] - e[m]) ** 2 / e[m]).sum(); df = ((t.sum(1) > 0).sum() - 1) * ((t.sum(0) > 0).sum() - 1)
    return x, df, (x - df) / np.sqrt(2 * df)


here = os.path.dirname(os.path.abspath(__file__))
un = clauses_lp(range(7, 16)); so = clauses_lp([0, 1, 2, 3, 4, 5, 6, 16, 17])
print("chi-square of the length-pair table against independence (z in brackets), lags 1-4")
for nm, c in (("unsolved (2,896 words)", un), ("solved pages (739 words)", so)):
    print(f"  {nm:28s} " + "   ".join("%.0f on %d (z %+.1f)" % chi(c, L) for L in range(1, 5)))
for spell, nm in ((plain_spell, "Emerson letter spelling"), (rune_spell, "Emerson rune spelling")):
    ec = clauses_text(os.path.join(here, "..", "data", "texts", "emerson_essays1.txt"), spell)
    zs = {L: [] for L in range(1, 5)}; i = 0
    while len(zs[1]) < 20:
        part = []; n = 0
        while n < 2896:
            part.append(ec[i]); n += len(ec[i]); i += 1
        for L in range(1, 5):
            zs[L].append(chi(part, L)[2])
    print(f"  {nm}, 20 samples of 2,896 words: z at lag 1: {np.mean(zs[1]):+.1f} (sd {np.std(zs[1]):.1f}, smallest {min(zs[1]):+.1f}); lag 2: {np.mean(zs[2]):+.1f}; lag 3: {np.mean(zs[3]):+.1f}; lag 4: {np.mean(zs[4]):+.1f}")
