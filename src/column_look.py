import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
N = 29
rng = np.random.default_rng(4)
rows = []
for k in range(7, 16):
    col = 0; line = 0; page = 0
    for ch in S[k]:
        if ch in lp.RUNE_IDX:
            rows.append([lp.RUNE_IDX[ch], col, k, line, page]); col += 1
        elif ch == chr(10): col = 0; line += 1
        elif ch == "%": page += 1
R = np.array(rows); c = R[:, 0]; col = R[:, 1]
tot = np.bincount(c, minlength=N) / len(c)
print("column: runes, chi-square (28 df), z; largest cell")
for j in range(0, 26):
    x = c[col == j]; h = np.bincount(x, minlength=N); e = len(x) * tot
    chi = ((h - e) ** 2 / e).sum(); i = int(np.argmax((h - e) / np.sqrt(e)))
    print(f"  {j:2d}: {len(x):4d}  {chi:6.1f}  z {(chi - 28) / np.sqrt(56):+5.2f}   {lp.LAT[i]} {h[i]} (expected {e[i]:.1f})")
# line length distribution
import collections
ll = collections.Counter()
key = R[:, 2] * 1000000 + R[:, 4] * 1000 + R[:, 3]
_, cnt = np.unique(key, return_counts=True)
print("line lengths:", sorted(collections.Counter(cnt).items()))
# the last rune of each line, the first rune of each line
_, first = np.unique(key, return_index=True)
last = np.r_[first[1:] - 1, len(c) - 1]
for name, ix in (("first rune of the line", first), ("last rune of the line", last)):
    x = c[ix]; h = np.bincount(x, minlength=N); e = len(x) * tot; chi = ((h - e) ** 2 / e).sum()
    print(f"{name}: {len(x)} runes, chi-square {chi:.1f} on 28, z {(chi - 28) / np.sqrt(56):+.2f}")
