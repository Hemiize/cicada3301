"""If every word has its own alphabets, are they shared between words?
Equal runes at (word w, place j) and (word w + dw, place j'): rate for every dw = 1..8 and
j, j' = 0..7, counted from the word start and from the word end.  Shared alphabets give
the English rate (about 6 %) instead of 3.45 %.  Also j taken mod 5.  Printed: the largest
deviations and how large the largest is in texts with the words in random order."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
from words2 import word_spans2
N = 29; PAD = 8
rng = np.random.default_rng(2)
secs = []
for k in range(7, 16):
    c = np.array(lp.idx(S[k]))
    secs.append([c[a:b] for a, b in word_spans2(S[k])])


def table(ws, mode):
    """(words, PAD) array, -1 where the word is shorter. mode 'start' | 'end' | 'mod5' (first rune of each class)."""
    T = -np.ones((len(ws), PAD), dtype=np.int64)
    for i, w in enumerate(ws):
        if mode == "start":
            L = min(len(w), PAD); T[i, :L] = w[:L]
        elif mode == "end":
            L = min(len(w), PAD); T[i, :L] = w[::-1][:L]
    return T


def scan(order=None):
    out = []
    for mode in ("start", "end"):
        H = np.zeros((9, PAD, PAD)); M = np.zeros((9, PAD, PAD))
        for ws in secs:
            if order is not None:
                ws = [ws[i] for i in rng.permutation(len(ws))]
            T = table(ws, mode)
            for dw in range(1, 9):
                A = T[:-dw][:, :, None]; B = T[dw:][:, None, :]
                ok = (A >= 0) & (B >= 0)
                H[dw] += ((A == B) & ok).sum(0); M[dw] += ok.sum(0)
        E = M / N
        Z = np.where(M > 150, (H - E) / np.sqrt(np.maximum(E, 1e-9) * (1 - 1 / N)), 0)
        for dw in range(1, 9):
            for j in range(PAD):
                for j2 in range(PAD):
                    if M[dw, j, j2] > 150:
                        out.append((float(Z[dw, j, j2]), mode, dw, j, j2, int(H[dw, j, j2]), int(M[dw, j, j2])))
    return out


res = scan(); res.sort(reverse=True)
print(len(res), "cells; largest surpluses of equal runes:")
for z, mode, dw, j, j2, h, m in res[:10]:
    print(f"  z = {z:+.2f}  from word {mode}: place {j} and place {j2} of the word {dw} later: {h}/{m} = {100 * h / m:.2f} %")
print("largest deficits:")
for z, mode, dw, j, j2, h, m in res[-4:]:
    print(f"  z = {z:+.2f}  from word {mode}: place {j} and place {j2} of the word {dw} later: {h}/{m} = {100 * h / m:.2f} %")
mx = [max(x[0] for x in scan(order=True)) for _ in range(40)]
print(f"words in random order, largest z of 40 runs: mean {np.mean(mx):.2f}, max {np.max(mx):.2f}")
zz = np.array([x[0] for x in res]); print(f"all cells: mean z {zz.mean():+.3f}, sd {zz.std():.3f}")
