import sys
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np, lp, cumsum_key as CK
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]; j = Ly["j"].astype(int)
wi = w - w[0]; L = np.bincount(wi); nw = len(L); n = len(c)
prevL = np.r_[0, L[:-1]]; nextL = np.r_[L[1:], 0]
P0 = 1 / 28.0  # no-doubles corrected chance for unequal neighbours is close to 1/28 at short distance; use the overall in-word rate at distances 2..4,6..9 instead
def table(attr, name, vals):
    print(f"\nequal runes d apart inside a word, by {name} (equal/pairs, z against 3.5 %):")
    for d in (2, 3, 4, 5, 6, 7, 8, 10):
        same = (wi[:-d] == wi[d:]); eq = (c[:-d] == c[d:]) & same; a = attr[wi[:-d]]
        line = f"  d={d}: "
        for v in vals:
            m = same & (a == v) if v < vals[-1] else same & (a >= v)
            k = int(eq[m].sum()); N = int(m.sum())
            if N < 30: line += f"  {v}{'+' if v == vals[-1] else ''}: -"; continue
            z = (k - N * 0.035) / (N * 0.035 * 0.965) ** .5
            line += f"  {v}{'+' if v == vals[-1] else ''}: {k}/{N} ({z:+.1f})"
        print(line)
table(prevL, "length of the word before", [1, 2, 3, 4, 5, 6, 7, 8, 9])
table(nextL, "length of the word after", [1, 2, 3, 4, 5, 6, 7, 8, 9])
table(L, "length of the word itself", [6, 7, 8, 9, 10, 11, 12])
# by place of the first rune of the pair
print("\nd=5 by place of the first rune (0-based):")
d = 5; same = wi[:-d] == wi[d:]; eq = (c[:-d] == c[d:]) & same
for p in range(0, 8):
    m = same & (j[:-d] == p); print(f"  place {p}: {int(eq[m].sum())}/{int(m.sum())} = {100 * eq[m].sum() / max(m.sum(), 1):.2f} %")
# by distance from the word end of the second rune
end = (L[wi] - 1 - j)
print("d=5 by distance of the second rune from the word end:")
for p in range(0, 8):
    m = same & (end[d:] == p); print(f"  {p} from the end: {int(eq[m].sum())}/{int(m.sum())} = {100 * eq[m].sum() / max(m.sum(), 1):.2f} %")
