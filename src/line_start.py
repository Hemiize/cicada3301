import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
N = 29
rows = []
for k in range(0, 18):
    col = 0; line = 0; page = 0; inword = False; place = 0; prev = "start"
    for ch in S[k]:
        if ch in lp.RUNE_IDX:
            if not inword: inword = True; place = 0
            rows.append([lp.RUNE_IDX[ch], col, k, line, page, place, 0]); col += 1; place += 1
        elif ch == chr(10): col = 0; line += 1
        elif ch == "%": page += 1
        elif ch == "/": pass
        else: inword = False
R = np.array(rows)
uns = (R[:, 2] >= 7) & (R[:, 2] <= 15)
c = R[:, 0]
tot = np.bincount(c[uns], minlength=N) / uns.sum()
first = uns & (R[:, 1] == 0)
h = np.bincount(c[first], minlength=N); e = first.sum() * tot
print("first rune of the line, unsolved sections:", first.sum(), "lines")
print("  rune: found (expected) z")
for i in np.argsort(-(h - e) / np.sqrt(e)):
    print(f"   {lp.LAT[i]:3s} {h[i]:3d} ({e[i]:5.1f}) {(h[i] - e[i]) / np.sqrt(e[i]):+5.2f}")
print("per section: lines, chi-square on 28")
for k in range(7, 16):
    s = first & (R[:, 2] == k)
    if s.sum() < 30: continue
    hh = np.bincount(c[s], minlength=N); ee = s.sum() * tot
    print(f"   section {k}: {s.sum():3d} lines  chi-square {((hh - ee) ** 2 / ee).sum():5.1f}   EA {hh[28]}, top " + ", ".join(f"{lp.LAT[i]} {hh[i]}" for i in np.argsort(-hh)[:4]))
# word-initial or mid-word line starts
ws = first & (R[:, 5] == 0); mid = first & (R[:, 5] > 0)
for name, s in (("line starts with a new word", ws), ("line starts inside a word", mid)):
    hh = np.bincount(c[s], minlength=N); ee = s.sum() * tot
    print(f"{name}: {s.sum()} lines, chi-square {((hh - ee) ** 2 / ee).sum():.1f} on 28; EA {hh[28]} (expected {ee[28]:.1f})")
# first line of the page vs other lines
# all word-initial runes for comparison
wi = uns & (R[:, 5] == 0)
hh = np.bincount(c[wi], minlength=N); ee = wi.sum() * tot
print(f"all word-initial runes: {wi.sum()}, chi-square {((hh - ee) ** 2 / ee).sum():.1f} on 28")
# solved sections ciphertext for comparison
sol = ~uns & (R[:, 1] == 0)
print("solved sections, first rune of the line:", sol.sum())
