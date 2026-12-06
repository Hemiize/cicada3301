"""Where exactly does the in-word echo sit?  Equal runes g apart inside one word, tabulated by
(a) place of the first rune counted from the word start, (b) place of the second rune counted from
the word end, (c) word length.  Also: surviving doubles by place in the word, and echo at distance
g split by the length of the previous / next word (a word-by-word key would give g = that length)."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import section_sweep as SS
from solved import S
from words2 import word_spans2
import lp
N = 29
words = []          # (section, cipher array)
for k in SS.SECS:
    c = np.array(lp.idx(S[k]))
    sp = word_spans2(S[k])
    for a, b in sp:
        words.append((k, c[a:b]))
print(len(words), "words")
def z(h, n, p=1 / N):
    return (h - n * p) / np.sqrt(max(n * p * (1 - p), 1e-9))
for g in (4, 5, 6, 7):
    print(f"distance {g}: by place of first rune from word start / by place of second rune from word end / by word length")
    fs = {}; fe = {}; fl = {}
    for k, w in words:
        L = len(w)
        for i in range(L - g):
            e = int(w[i] == w[i + g])
            for d, key in ((fs, i), (fe, L - 1 - (i + g)), (fl, L)):
                v = d.setdefault(key, [0, 0]); v[0] += e; v[1] += 1
    for nm, d in (("from start", fs), ("from end  ", fe), ("length    ", fl)):
        print("   " + nm + "  " + "  ".join(f"{key}: {h}/{n}={100 * h / n:.1f}% (z{z(h, n):+.1f})" for key, (h, n) in sorted(d.items()) if n >= 60))
# doubles by place in word of the second rune, and across breaks by lengths
print("surviving doubles inside words by place of the second rune (mod 5) and by exact place:")
d5 = {}; dp = {}
for k, w in words:
    for i in range(1, len(w)):
        e = int(w[i] == w[i - 1])
        for d, key in ((d5, i % 5), (dp, i)):
            v = d.setdefault(key, [0, 0]); v[0] += e; v[1] += 1
print("   mod 5: " + "  ".join(f"{key}: {h}/{n}={100 * h / n:.2f}%" for key, (h, n) in sorted(d5.items())))
print("   place: " + "  ".join(f"{key}: {h}/{n}" for key, (h, n) in sorted(dp.items()) if n >= 100))
# echo at distance g by previous-word length and next-word length
print("echo inside a word at distance g, split by the length of the previous word (rows g = 2..8, columns previous length 1..8), z values:")
for which in ("previous", "next"):
    print("  " + which + " word:")
    T = np.zeros((9, 10, 2))
    for j in range(len(words)):
        jj = j - 1 if which == "previous" else j + 1
        if jj < 0 or jj >= len(words) or words[jj][0] != words[j][0]:
            continue
        Lp = min(len(words[jj][1]), 9); w = words[j][1]
        for g in range(2, 9):
            if len(w) > g:
                T[g, Lp, 0] += int((w[:-g] == w[g:]).sum()); T[g, Lp, 1] += len(w) - g
    for g in range(2, 9):
        print(f"   g={g}: " + " ".join(f"{z(T[g, L, 0], T[g, L, 1]):+5.1f}" for L in range(1, 10)))
    diag = sum(T[g, g, 0] for g in range(2, 9)); dn = sum(T[g, g, 1] for g in range(2, 9))
    print(f"   distance = length of the {which} word: {int(diag)}/{int(dn)} = {100 * diag / dn:.2f} %  z {z(diag, dn):+.2f}")
