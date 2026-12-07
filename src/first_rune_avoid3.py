"""First-rune avoidance among odd-sum words of equal length: what defines "near"?
(1) rank inside the class (odd-sum words of one length, in text order): pairs of rank distance
    1, 2, 3, split by text distance <= 5 / 6-15 / 16+;
(2) pairs up to 5 text words apart: same sentence or across a sentence end; same line or not;
(3) by rune distance between the two first runes (bands);
(4) windows of 6 consecutive text words: number of odd-sum words of equal length inside, and
    whether their first runes are all different (count of windows with a repeat), against the
    permutation null;
(5) the same avoidance for other cut-offs of "odd": words whose index sum is odd, by the
    number of odd-index runes in the word (1, 3, 5, ...)."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
N = 29
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]; sec = Ly["sec"]; cl = Ly["cl"]; ln = Ly["ln"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L); ws = np.add.reduceat(c, first); beta = ws % 2
f0 = c[first]; sent = sec[first] * 10000 + cl[first]; line = sec[first] * 10000 + ln[first]
nodd = np.add.reduceat(c % 2, first)
print("(1) odd-sum words of one length, by rank distance inside that class and by text distance: agreements / pairs")
for r in (1, 2, 3, 4):
    cnt = {"<=5": [0, 0], "6-15": [0, 0], "16+": [0, 0]}
    for l in np.unique(L):
        ix = np.flatnonzero((beta == 1) & (L == l))
        for a, b in zip(ix[:-r], ix[r:]):
            k = "<=5" if b - a <= 5 else "6-15" if b - a <= 15 else "16+"
            cnt[k][0] += f0[a] == f0[b]; cnt[k][1] += 1
    print(f"     rank distance {r}: " + "   ".join(f"text distance {k}: {v[0]}/{v[1]} (flat {v[1] / N:.1f})" for k, v in cnt.items()))
print("(2) odd-odd equal-length pairs up to 5 text words apart:")
t = {"same sentence": [0, 0], "across a sentence end": [0, 0], "same line": [0, 0], "different line": [0, 0]}
bands = {(1, 9): [0, 0], (10, 19): [0, 0], (20, 29): [0, 0], (30, 99): [0, 0]}
for d in range(1, 6):
    for a in range(nw - d):
        b = a + d
        if beta[a] == 1 and beta[b] == 1 and L[a] == L[b]:
            e = f0[a] == f0[b]
            k = "same sentence" if sent[a] == sent[b] else "across a sentence end"; t[k][0] += e; t[k][1] += 1
            k = "same line" if line[a] == line[b] else "different line"; t[k][0] += e; t[k][1] += 1
            rd = first[b] - first[a]
            for (lo, hi), v in bands.items():
                if lo <= rd <= hi: v[0] += e; v[1] += 1
print("     " + "   ".join(f"{k}: {v[0]}/{v[1]} (flat {v[1] / N:.1f})" for k, v in t.items()))
print("(3) by rune distance: " + "   ".join(f"{lo}-{hi}: {v[0]}/{v[1]} (flat {v[1] / N:.1f})" for (lo, hi), v in bands.items()))
print("(5) both words odd-sum, equal length, up to 5 apart, by the number of odd-index runes in each word (1 / 3+):")
t = {}
for d in range(1, 6):
    for a in range(nw - d):
        b = a + d
        if beta[a] == 1 and beta[b] == 1 and L[a] == L[b]:
            k = tuple(sorted((min(int(nodd[a]), 3), min(int(nodd[b]), 3)))); v = t.setdefault(k, [0, 0]); v[0] += f0[a] == f0[b]; v[1] += 1
print("     " + "   ".join(f"{k}: {v[0]}/{v[1]}" for k, v in sorted(t.items())))
print("(6) the same avoidance for pairs at text distance 6-10 and 11-20 (odd-odd, equal length): ", end="")
for lo, hi in ((6, 10), (11, 20), (21, 40)):
    e = n = 0
    for d in range(lo, hi + 1):
        a = np.arange(nw - d); b = a + d; m = (beta[a] == 1) & (beta[b] == 1) & (L[a] == L[b]); e += (f0[a] == f0[b])[m].sum(); n += m.sum()
    print(f"{lo}-{hi}: {e}/{n} (flat {n / N:.1f})", end="   ")
print()
