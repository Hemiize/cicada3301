"""Doubles and neighbour relations by the parity class of the word.
(1) doubles inside words, by parity of the word's index sum (a double adds an even number, so
    for independent runes the split is a coin flip);
(2) doubles across a word break, by the parity of the word before and after;
(3) difference and sum of neighbouring runes mod 29, separately inside even-sum and odd-sum
    words: is anything other than difference 0 suppressed or raised in one class?
(4) the same for neighbours at distance 2-6 inside words (differences only), per class."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
N = 29
Ly = CK.layout(); c = Ly["c"]; w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; ws = np.add.reduceat(c, first); beta = ws % 2
b = beta[wi]
same = wi[1:] == wi[:-1]; eq = c[1:] == c[:-1]
print("(1) doubles inside words: even-sum words %d of %d pairs (%.2f %%), odd-sum words %d of %d (%.2f %%)" % (
    (eq & same & (b[1:] == 0)).sum(), (same & (b[1:] == 0)).sum(), 100 * (eq & same & (b[1:] == 0)).sum() / (same & (b[1:] == 0)).sum(),
    (eq & same & (b[1:] == 1)).sum(), (same & (b[1:] == 1)).sum(), 100 * (eq & same & (b[1:] == 1)).sum() / (same & (b[1:] == 1)).sum()))
print("(2) doubles across a word break, by parity of the word before / after:")
for x in (0, 1):
    for y in (0, 1):
        m = ~same & (b[:-1] == x) & (b[1:] == y)
        print(f"     {'even' if x == 0 else 'odd '} | {'even' if y == 0 else 'odd '}: {(eq & m).sum()} of {m.sum()}")
print("(3) neighbours inside words: chi-square of the difference and of the sum mod 29 (28 degrees of freedom; difference 0 left out for the difference, 27 df)")
for d in range(1, 7):
    line = f"   distance {d}:"
    for cls in (0, 1):
        m = (wi[d:] == wi[:-d]) & (b[d:] == cls)
        df = (c[d:] - c[:-d])[m] % N; sm = (c[d:] + c[:-d])[m] % N
        hd = np.bincount(df, minlength=N).astype(float); hs = np.bincount(sm, minlength=N).astype(float)
        e1 = hd[1:].sum() / 28; chi_d = ((hd[1:] - e1) ** 2 / e1).sum(); e2 = hs.sum() / N; chi_s = ((hs - e2) ** 2 / e2).sum()
        top = np.argsort(-np.abs(hd[1:] - e1))[:2] + 1
        line += f"  {'even' if cls == 0 else 'odd'}: n {m.sum()}, diff chi2 {chi_d:.1f}, sum chi2 {chi_s:.1f}, diff 0: {int(hd[0])} (flat {m.sum() / N:.0f}), most off: " + ", ".join(f"{int(t)}: {int(hd[t])}" for t in top) + ";"
    print(line)
# sums: the sum mod 29 in an even-sum word is constrained by parity only through integers; show the integer parity of pairs instead
print("(5) integer parity of neighbour pairs inside words (both even / mixed / both odd index):")
par = c % 2
for cls in (0, 1):
    m = same & (b[1:] == cls); a = par[:-1][m] + par[1:][m]
    print(f"     {'even' if cls == 0 else 'odd '}-sum words: {np.bincount(a, minlength=3).tolist()} of {m.sum()}")
