import sys; sys.stdout.reconfigure(encoding="utf-8"); import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, lp, cumsum_key as CK
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]; j = Ly["j"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; ws = np.add.reduceat(c, first); beta = ws % 2
rb = beta[wi]; rl = L[wi]; je = rl - 1 - j
for b in (0, 1):
    tot = 0; df = 0
    line = []
    for p in range(8):
        m = (rb == b) & (j == p); n = m.sum(); t = np.bincount(c[m], minlength=29); x = ((t - n / 29) ** 2 / (n / 29)).sum(); line.append(f"p{p}: {x:.1f} (n {n})"); 
        if p < 5: tot += x; df += 28
    print("even" if b == 0 else "odd", "from start:", "  ".join(line), f"| places 0-4 pooled {tot:.1f} on {df}, z {(tot - df) / np.sqrt(2 * df):+.2f}")
    line = []; tot = 0
    for p in range(5):
        m = (rb == b) & (je == p); n = m.sum(); t = np.bincount(c[m], minlength=29); x = ((t - n / 29) ** 2 / (n / 29)).sum(); line.append(f"e{p}: {x:.1f}"); tot += x
    print("    from end:", "  ".join(line), f"| pooled z {(tot - 140) / np.sqrt(280):+.2f}")
    # by place mod 5
    tot = 0
    for p in range(5):
        m = (rb == b) & (j % 5 == p); n = m.sum(); t = np.bincount(c[m], minlength=29); tot += ((t - n / 29) ** 2 / (n / 29)).sum()
    print(f"    place mod 5 pooled z {(tot - 140) / np.sqrt(280):+.2f}")
# note: for even-sum words the parity constraint itself distorts counts of one-rune words (only even runes)
for b in (0, 1):
    for l in (1, 2, 3):
        m = (rb == b) & (rl == l) & (j == 0); t = np.bincount(c[m], minlength=29)
        print("even" if b == 0 else "odd", "length", l, "first rune counts:", " ".join(map(str, t)))
