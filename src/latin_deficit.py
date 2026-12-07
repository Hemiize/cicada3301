"""Idea: the alphabets of nearby words at one place are rows of a Latin square (no two rows send
a letter to the same rune).  Words under DIFFERENT rows then agree only when their letters
differ, so pairs with a high letter coincidence (equal-length short words: THE/THE, A/A) fall
BELOW the flat rate, by the factor (1 - kappa) * 29/28.  Words under the SAME row agree at rate
kappa.  Test: agreement at the same place for pairs up to K text words apart, by class pair
(even-even, odd-odd, even-odd), word length (equal-length pairs, by length) and place.
Reference kappa: letter coincidence at the same place for such pairs in English (Emerson and
the read pages, rune spelling)."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
from words2 import rune_spell, plain_spell, text_words
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = 29; K = 5
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L); ws = np.add.reduceat(c, first); beta = ws % 2
words = [tuple(c[first[q]:first[q] + L[q]]) for q in range(nw)]


def table(words, cls, K=K):
    """dict key (pair class, 'L'+len or 'diff', place) -> [equal, total]"""
    T = {}
    for a in range(len(words)):
        for b in range(a + 1, min(a + K + 1, len(words))):
            pc = "EE" if cls[a] == 0 and cls[b] == 0 else "OO" if cls[a] == 1 and cls[b] == 1 else "EO"
            la, lb = len(words[a]), len(words[b])
            lk = f"L{min(la, 6)}" if la == lb else "diff"
            for j in range(min(la, lb, 4)):
                for key in ((pc, lk, j), (pc, lk, "all"), (pc, "equal" if la == lb else "diff", "all"), ("all", lk, "all")):
                    t = T.setdefault(key, [0, 0]); t[0] += words[a][j] == words[b][j]; t[1] += 1
    return T


T = table(words, beta)
def show(T, key, p0=1 / N):
    e, n = T.get(key, [0, 0])
    return f"{e}/{n} ({100 * e / max(n, 1):.2f} %, z {(e - n * p0) / np.sqrt(max(n, 1) * p0 * (1 - p0)):+.1f})"
print(f"unread text, pairs up to {K} text words apart, same place (places 0-3), flat rate 3.45 %")
for pc in ("EE", "OO", "EO", "all"):
    print(f"  {pc}:")
    for lk in ("L1", "L2", "L3", "L4", "L5", "L6", "equal", "diff"):
        if (pc, lk, "all") in T: print(f"     {lk:6s} {show(T, (pc, lk, 'all'))}" + ("   by place: " + "  ".join(show(T, (pc, lk, j)) for j in range(4) if (pc, lk, j) in T) if pc != "all" and lk.startswith("L") else ""))
# English reference
for name, rel, spell in (("Emerson, rune spelling", "data/texts/emerson_essays1.txt", rune_spell), ("Emerson, letters", "data/texts/emerson_essays1.txt", plain_spell)):
    ew = [tuple(spell(x)) for x in text_words(os.path.join(ROOT, rel))[3000:23000]]
    ew = [x for x in ew if len(x)]
    Te = table(ew, np.zeros(len(ew), dtype=int))
    print(f"{name}: letter coincidence kappa at the same place, pairs up to {K} words apart: " + "  ".join(f"{lk}: {100 * Te[('EE', lk, 'all')][0] / Te[('EE', lk, 'all')][1]:.1f} %" for lk in ("L1", "L2", "L3", "L4", "L5", "L6", "equal", "diff")))
    print("   predicted rate under different Latin rows, (1 - kappa)/28: " + "  ".join(f"{lk}: {100 * (1 - Te[('EE', lk, 'all')][0] / Te[('EE', lk, 'all')][1]) / 28:.2f} %" for lk in ("L1", "L2", "L3", "L4", "L5", "L6", "equal", "diff")))
