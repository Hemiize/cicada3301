"""Word-level autokey on PLAINTEXT (key of a word = symbols of the previous five plaintext
words) cannot be tested through the cipher context, but two words d apart would share key
symbols at places shifted by d (or by -d, or cyclically mod 5).  Table: agreement between place
j of the first word and place k of the second, by distance d = 1..6 in text words and shift
(k - j) mod 5 (places taken mod 5, so the five-cycle is folded in) and by plain shift k - j in
-5..5; class pairs even-even, odd-odd, even-odd, all.  z against the flat rate 1/29.
Control: Emerson enciphered with 29 random alphabets picked by the first plaintext letters of
the previous five words (place j uses the word (j mod 5) + 1 back)."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
from words2 import plain_spell, text_words
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = 29; p0 = 1 / N


def tables(words, beta, label, D=6):
    nw = len(words)
    for cname, want in (("all", None), ("even-even", 0), ("odd-odd", 2), ("even-odd", 1)):
        A = np.zeros((D + 1, 5)); T = np.zeros((D + 1, 5)); A2 = np.zeros((D + 1, 11)); T2 = np.zeros((D + 1, 11))
        for d in range(1, D + 1):
            for a in range(nw - d):
                b = a + d
                if want is not None and beta[a] + beta[b] != want: continue
                wa, wb = words[a], words[b]
                for j, x in enumerate(wa):
                    for k, y in enumerate(wb):
                        s = (k - j) % 5; T[d, s] += 1; A[d, s] += x == y
                        if -5 <= k - j <= 5: T2[d, k - j + 5] += 1; A2[d, k - j + 5] += x == y
        Z = (A - T * p0) / np.sqrt(np.maximum(T, 1) * p0 * (1 - p0)); Z2 = (A2 - T2 * p0) / np.sqrt(np.maximum(T2, 1) * p0 * (1 - p0))
        print(f"{label}, {cname}: z by distance (rows 1..{D}) and shift (k - j) mod 5 = 0..4   |   plain shift k - j = -5..+5")
        for d in range(1, D + 1):
            print(f"   {d}: " + " ".join(f"{v:+5.1f}" for v in Z[d]) + "   |   " + " ".join(f"{v:+5.1f}" for v in Z2[d]))


if __name__ == "__main__":
    Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
    wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]
    words = [tuple(c[first[q]:first[q] + L[q]]) for q in range(len(L))]; beta = np.array([sum(x) % 2 for x in words])
    rng = np.random.default_rng(4)
    pw = [tuple(plain_spell(x)) for x in text_words(os.path.join(ROOT, "data", "texts", "emerson_essays1.txt"))[4000:4000 + len(words)]]
    tab = np.array([rng.permutation(N) for _ in range(N)]); cw = []
    for n, x in enumerate(pw):
        cw.append(tuple(int(tab[pw[n - 1 - (j % 5)][0] if n - 1 - (j % 5) >= 0 else 0, p]) for j, p in enumerate(x)))
    tables(cw, np.array([sum(x) % 2 for x in cw]), "control")
    tables(words, beta, "unread text")
