"""Echo rate by the NUMBER of odd-index runes in the word (not only its parity), and by sum mod 4 split by
that number; pairs five apart inside words.  Output: parity_count.txt"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, cumsum_key as CK
Ly = CK.layout(); c = Ly["c"].astype(int); n = len(c); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; ws = np.add.reduceat(c, first)
k = np.add.reduceat(c % 2, first)               # odd-index runes per word
h = np.add.reduceat(c // 2, first)              # sum of the halves
i = np.arange(n - 5); i = i[wi[i] == wi[i + 5]]; eq = c[i] == c[i + 5]; W = wi[i]
print("pairs", len(i), "equal", int(eq.sum()))
print("by number of odd-index runes in the word:")
for v in range(0, 11):
    m = k[W] == v
    if m.sum(): print(f"  {v:2d} odd runes: {int(eq[m].sum()):3d}/{int(m.sum()):4d} = {100*eq[m].mean():5.2f} %")
print("by number of even-index runes in the word:")
for v in range(0, 11):
    m = (L[W] - k[W]) == v
    if m.sum(): print(f"  {v:2d} even runes: {int(eq[m].sum()):3d}/{int(m.sum()):4d} = {100*eq[m].mean():5.2f} %")
print("by sum of the halves (index // 2) mod 2, inside each parity class:")
for par in (0, 1):
    for v in (0, 1):
        m = (ws[W] % 2 == par) & (h[W] % 2 == v)
        print(f"  word sum {'even' if par == 0 else 'odd'}, halves sum {'even' if v == 0 else 'odd'}: {int(eq[m].sum())}/{int(m.sum())} = {100*eq[m].mean():.2f} %")
print("by word length and parity:")
for l in range(6, 15):
    m = L[W] == l
    e = m & (ws[W] % 2 == 0); o = m & (ws[W] % 2 == 1)
    print(f"  L={l:2d}: even {int(eq[e].sum())}/{int(e.sum())}  odd {int(eq[o].sum())}/{int(o.sum())}")
# parity of the pair's own runes, and of the two halves of the word
print("parity of the echo rune itself (equal pairs only): even-index", int((c[i][eq] % 2 == 0).sum()), "odd-index", int((c[i][eq] % 2 == 1).sum()))
