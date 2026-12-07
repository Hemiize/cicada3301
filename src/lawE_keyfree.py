"""Key-free consequence of index law E (key index = word number + place): rune j of word w and
rune j-d of word w+d would be enciphered with the same key value, whatever the key stream is, so
they would coincide like two letters of English (about 6 %) instead of 3.4 %.  Counted on the
runes and on the non-zero steps, for d = 1..4, against the same count with the place shifted by
one (a wrong pairing) and against 1/29 (1/28 for steps)."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from solved import S
from words2 import word_spans2
N = 29
words = []; steps = []
for k in range(7, 16):
    r = np.array(lp.idx(S[k])); d = np.zeros(len(r), dtype=int); d[1:] = (r[1:] - r[:-1]) % N
    for a, b in word_spans2(S[k]):
        words.append(r[a:b]); steps.append(d[a:b])


def count(seqs, d, shift, zero_out=False):
    hit = tot = 0
    for w in range(len(seqs) - d):
        x = seqs[w]; y = seqs[w + d]
        for j in range(len(x)):
            jj = j - d + shift
            if 0 <= jj < len(y):
                if zero_out and (x[j] == 0 or y[jj] == 0):
                    continue
                tot += 1; hit += x[j] == y[jj]
    return hit, tot


for nm, seqs, zo, ch in (("runes", words, False, 1 / 29), ("non-zero steps", steps, True, 1 / 28)):
    print(nm)
    for d in (1, 2, 3, 4):
        h, t = count(seqs, d, 0, zo); se = np.sqrt(ch * (1 - ch) / t)
        others = [count(seqs, d, sh, zo) for sh in (-2, -1, 1, 2)]
        print(f"   word distance {d}: same key index: {h} of {t} = {100 * h / t:.2f} % (z {(h / t - ch) / se:+.2f}); wrong pairings: " + ", ".join(f"{100 * a / b:.2f} %" for a, b in others))
