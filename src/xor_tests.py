"""Bitwise structure.  All earlier key tests used arithmetic mod 29 (added or multiplied keys) or
were free of any arithmetic.  The echo's link to the parity of the word sum suggests looking at
the rune index as a 5-bit number.  Tests:
 1. XOR of two runes d apart inside a word (d = 1..8), histogram over 0..31 against the exact
    expectation for independent flat runes; for all words and by the parity of the word sum.
 2. The same for AND-free single bits: is bit b of c_j equal to bit b of c_(j+d) more often than
    chance?  (A key that is XORed and reused d apart leaves the plaintext's bit agreement.)
 3. Control: English enciphered with c = p XOR k, key of five fresh 5-bit values per word, values
    above 28 redrawn."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
from words2 import text_words, plain_spell
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
n = len(c); wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L)
ws = np.add.reduceat(c, first)
# expectation of a XOR b for a != b uniform (doubles nearly absent at d = 1; for d > 1 include a = b)
A, B = np.meshgrid(np.arange(29), np.arange(29)); X = (A ^ B).ravel()
EX = np.bincount(X, minlength=32) / 841.0
def xor_test(cc, wi_, sel=None, label=""):
    for d in range(2, 9):
        same = wi_[:-d] == wi_[d:]; ix = np.flatnonzero(same)
        if sel is not None: ix = ix[sel[wi_[ix]]]
        x = cc[ix] ^ cc[ix + d]; h = np.bincount(x, minlength=32).astype(float); N = len(ix)
        e = EX * N; chi = ((h[1:] - e[1:] * (N - h[0]) / (N - e[0])) ** 2 / (e[1:] * (N - h[0]) / (N - e[0]))).sum()
        bits = " ".join(f"{np.mean(((cc[ix] >> b) & 1) == ((cc[ix + d] >> b) & 1)):.3f}" for b in range(5))
        print(f"  {label} d={d}: {N} pairs; XOR histogram without zero: chi-square {chi:.1f} on 30; agreement of bits 0-4: {bits}")
# chance agreement per bit for flat runes
pb = [np.mean(((A >> b) & 1) == ((B >> b) & 1)) for b in range(5)]
print("chance agreement of bits 0-4 for flat independent runes:", " ".join(f"{v:.3f}" for v in pb))
print("unread text, all words:"); xor_test(c, wi)
print("unread text, words with an even index sum:"); xor_test(c, wi, ws % 2 == 0, "even")
print("unread text, words with an odd index sum:"); xor_test(c, wi, ws % 2 == 1, "odd")
# control
rng = np.random.default_rng(3)
tw = [list(plain_spell(x)) for x in text_words(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "texts", "emerson_essays1.txt"))[4000:4000 + nw]]
cc = []; ww = []
for k, x in enumerate(tw):
    key = rng.integers(0, 32, 5)
    for j_, v in enumerate(x):
        y = v ^ int(key[j_ % 5])
        while y > 28:
            key[j_ % 5] = rng.integers(0, 32); y = v ^ int(key[j_ % 5])
        cc.append(y); ww.append(k)
cc = np.array(cc); ww = np.array(ww)
print("control (English, five fresh XOR keys per word):"); xor_test(cc, ww)
