"""Do dynamic-substitution ciphers (Chaocipher and relatives) show the fingerprint of
the unsolved pages: flat rune frequencies but few doubled cipher symbols?
Simulated on English rune text (29 symbols)."""
import sys, os, random
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
from fingerprint import english_corpus

N = 29
eng = english_corpus(40000)
rnd = random.Random(5)


def stats(c):
    c = np.array(c)
    f = np.bincount(c, minlength=N)
    ioc = (f * (f - 1)).sum() / (len(c) * (len(c) - 1)) * N
    d1 = np.mean(c[1:] == c[:-1]); d2 = np.mean(c[2:] == c[:-2])
    return f"IoC {ioc:.3f}  doubles {d1:.4%}  lag-2 repeats {d2:.4%}"


def chao(pt, zen_l=1, zen_r=2, nadir=None):
    nadir = N // 2 if nadir is None else nadir
    L = list(range(N)); R = list(range(N)); rnd.shuffle(L); rnd.shuffle(R)
    out = []
    for p in pt:
        j = R.index(p); c = L[j]; out.append(c)
        L = L[j:] + L[:j]
        x = L.pop(zen_l); L.insert(nadir, x)
        R = R[j + 1:] + R[:j + 1]
        x = R.pop(zen_r); R.insert(nadir, x)
    return out


def mtf_cipher(pt, mode):
    """One mixed alphabet; after each rune the used cipher symbol is moved."""
    A = list(range(N)); rnd.shuffle(A)
    out = []
    for p in pt:
        c = A[p]; out.append(c)
        if mode == "swap-next":      # swap with the entry after it
            A[p], A[(p + 1) % N] = A[(p + 1) % N], A[p]
        elif mode == "to-front":
            A.pop(p); A.insert(0, c)
        elif mode == "rotate":       # rotate the alphabet so the used entry is at the end
            A = A[p + 1:] + A[:p + 1]
    return out


print("random text          :", stats([rnd.randrange(N) for _ in eng]))
print("unsolved pages       : IoC 1.000  doubles 0.66 %  lag-2 repeats normal (3.4 %)")
print("Chaocipher (29 runes):", stats(chao(eng)))
for zl, zr in ((1, 1), (2, 3), (1, 3), (3, 2)):
    print(f"Chaocipher variant zenith+{zl}/+{zr}:", stats(chao(eng, zl, zr)))
for m in ("swap-next", "to-front", "rotate"):
    print(f"one moving alphabet, {m:9s}:", stats(mtf_cipher(eng, m)))
