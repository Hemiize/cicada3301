"""Is one rune of a word an indicator that picks the alphabets of the rest, separately for each
word length and parity class?  (The pooled context scan mixed all lengths and both classes.)
For every class (even, odd, all), length L = 2..9 and indicator place i (first, last, second):
pairs of words anywhere in the text with the same length and the same indicator rune; share of
equal runes at each other place j, against pairs with different indicator runes (which removes
any global unevenness).  Summed over lengths into one z per class and indicator.
Control: Emerson, odd-sum words get an indicator rune in front that picks one of 29 random
alphabet sets per length."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
from words2 import plain_spell, text_words
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = 29


def scan(words, label):
    beta = np.array([sum(x) % 2 for x in words])
    print(label)
    for cname, sel in (("even", beta == 0), ("odd", beta == 1), ("all", np.ones(len(words), bool))):
        for iname in ("first", "second", "last"):
            A = T = 0; A0 = T0 = 0; per = []
            for L in range(2, 10):
                W = np.array([x for x, s in zip(words, sel) if s and len(x) == L])
                if len(W) < 20: continue
                ip = 0 if iname == "first" else 1 if iname == "second" else L - 1
                if ip >= L: continue
                same = W[:, None, ip] == W[None, :, ip]; iu = np.triu(np.ones((len(W), len(W)), bool), 1)
                a = t = a0 = t0 = 0
                for j in range(L):
                    if j == ip: continue
                    eq = W[:, None, j] == W[None, :, j]
                    a += (eq & same & iu).sum(); t += (same & iu).sum(); a0 += (eq & ~same & iu).sum(); t0 += (~same & iu).sum()
                A += a; T += t; A0 += a0; T0 += t0
                per.append(f"L{L}: {100 * a / max(t, 1):.2f}/{100 * a0 / max(t0, 1):.2f}")
            p0 = A0 / T0; z = (A - T * p0) / np.sqrt(T * p0 * (1 - p0))
            print(f"   {cname:4s} words, indicator = {iname:6s} rune: same indicator {A}/{T} ({100 * A / T:.3f} %), different {100 * p0:.3f} %, z {z:+.2f}   [" + "  ".join(per) + "]")


if __name__ == "__main__":
    Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
    wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]
    words = [tuple(c[first[q]:first[q] + L[q]]) for q in range(len(L))]
    rng = np.random.default_rng(6)
    pw = [tuple(plain_spell(x)) for x in text_words(os.path.join(ROOT, "data", "texts", "emerson_essays1.txt"))[4000:4000 + len(words)]]
    tabs = rng.permuted(np.tile(np.arange(N), (15, N, 14, 1)), axis=3)   # [length, indicator, place] -> alphabet
    cw = []
    for x in pw:
        if rng.random() < 0.5 and len(x) < 13:
            ind = int(rng.integers(N)); cw.append((ind,) + tuple(int(tabs[len(x) + 1, ind, j, p]) for j, p in enumerate(x)))
        else:
            cw.append(tuple(int(rng.permutation(N)[p]) for p in x))
    scan(cw, "control (half of the words: indicator rune in front picks the alphabets, per length)")
    scan(words, "unread text")
