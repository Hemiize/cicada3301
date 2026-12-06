"""On the first 'KNOW THIS' page some numbers of the 5x5 square are replaced by words with that
Gematria prime sum (SHADOWS = 341, CABAL = 341 ...): a number of the square is the sum of a unit of
text.  Do units of the unsolved cipher text (words, runs of 2-6 words, clauses, lines) hit the
numbers of the two squares more often than neighbouring numbers?  Control: the same count for the
number sets shifted by -40..+40."""
import sys, os, re
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from solved import S
from words2 import word_spans2
PR = [int(x) for x in lp.PRIME]
A = [272, 138, 341, 131, 151, 366, 199, 130, 320, 18, 226, 245, 91]
B = [434, 1311, 312, 278, 966, 204, 812, 934, 280, 1071, 626, 620, 809]
units = {"word": [], "2 words": [], "3 words": [], "4 words": [], "5 words": [], "clause": [], "line": [], "rune index sum of word": [], "index+1 sum of word": []}
for k in range(7, 16):
    t = S[k]; c = lp.idx(t); sp = word_spans2(t)
    ws = [sum(PR[x] for x in c[a:b]) for a, b in sp]
    units["word"] += ws
    for n in (2, 3, 4, 5):
        units[f"{n} words"] += [sum(ws[i:i + n]) for i in range(len(ws) - n + 1)]
    units["rune index sum of word"] += [sum(c[a:b]) for a, b in sp]; units["index+1 sum of word"] += [sum(x + 1 for x in c[a:b]) for a, b in sp]
    for part in re.split(r"\.", t):
        v = sum(PR[lp.RUNE_IDX[ch]] for ch in part if ch in lp.RUNE_IDX)
        if v: units["clause"].append(v)
    for part in t.split("/"):
        v = sum(PR[lp.RUNE_IDX[ch]] for ch in part if ch in lp.RUNE_IDX)
        if v: units["line"].append(v)
for name, vals in units.items():
    vals = np.array(vals); cnt = np.bincount(vals, minlength=3000)
    for sq, nums in (("A", A), ("B", B)):
        hit = sum(int(cnt[x]) for x in nums)
        ctl = np.array([sum(int(cnt[x + d]) for x in nums if 0 <= x + d < len(cnt)) for d in range(-40, 41) if d])
        z = (hit - ctl.mean()) / (ctl.std() + 1e-9)
        print(f"{name:24s} square {sq}: {hit:4d} units have a sum in the square; shifted number sets: {ctl.mean():6.1f} +- {ctl.std():.1f}  (z {z:+.1f})   [{len(vals)} units]")
# first units of each section
print("sums of the first words of each section (prime sums):")
for k in range(7, 16):
    c = lp.idx(S[k]); sp = word_spans2(S[k])[:8]
    print(f"  section {k}: " + " ".join(str(sum(PR[x] for x in c[a:b])) for a, b in sp))
