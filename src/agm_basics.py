"""Basics for the parity-split mechanism hunt.
1. Equal runes d apart inside words, d = 1..12, by parity class of the word's index sum.
2. Odd-sum words transformed (differences at lag 1..4, running sums, reversal-free variants): does the
   five-apart echo appear in the transformed word?  (Would show odd words = periodic cipher under feedback.)
3. English reference: letters five apart inside words (plain_spell), Emerson, weighted to the cipher's
   word-length distribution.
4. Distribution of the difference c[j+5]-c[j] mod 29 in even and odd words (near misses +-1 etc.)."""
import sys, os; sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, lp, cumsum_key as CK
from words2 import text_words, plain_spell
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L)
ws = np.add.reduceat(c, first); beta = ws % 2
words = [c[first[i]:first[i] + L[i]] for i in range(nw)]

def echo(wl, d, tf=None):
    e = n = 0
    for x in wl:
        if tf is not None: x = tf(x)
        if len(x) > d:
            e += int((x[d:] == x[:-d]).sum()); n += len(x) - d
    return e, n

print("1. equal runes d apart inside words, by parity of the word's index sum")
ev = [x for x, b in zip(words, beta) if b == 0]; od = [x for x, b in zip(words, beta) if b == 1]
for d in range(1, 13):
    e1, n1 = echo(ev, d); e2, n2 = echo(od, d)
    print(f"  d={d:2d}  even {e1:4d}/{n1:5d} = {100*e1/max(n1,1):5.2f} %   odd {e2:4d}/{n2:5d} = {100*e2/max(n2,1):5.2f} %")

print("\n2. transformed words: five-apart echo (and d=1..6) after a transform")
TF = {
  "diff lag1 (x[j]-x[j-1])": lambda x: (x[1:] - x[:-1]) % 29,
  "diff lag2": lambda x: (x[2:] - x[:-2]) % 29,
  "sum lag1 (x[j]+x[j-1])": lambda x: (x[1:] + x[:-1]) % 29,
  "running sum": lambda x: np.cumsum(x) % 29,
  "running alternating sum": lambda x: np.cumsum(x * (-1) ** np.arange(len(x))) % 29,
  "x[j]-j": lambda x: (x - np.arange(len(x))) % 29,
  "x[j]+j": lambda x: (x + np.arange(len(x))) % 29,
  "x[j]*(j+1)^-1": lambda x: (x * np.array([pow(j + 1, 27, 29) for j in range(len(x))])) % 29,
}
for nm, tf in TF.items():
    row = []
    for d in range(1, 7):
        e1, n1 = echo(ev, d, tf); e2, n2 = echo(od, d, tf)
        row.append(f"d{d}: e {100*e1/max(n1,1):4.1f} o {100*e2/max(n2,1):4.1f}")
    print(f"  {nm:28s} " + " | ".join(row))

print("\n3. English letters five apart inside words (Emerson, plain spelling), weighted to the cipher's lengths")
tw = [plain_spell(x) for x in text_words("data/texts/emerson_essays1.txt")]
tw = [np.array(x) for x in tw if len(x) > 0]
byL = {}
for x in tw:
    if len(x) > 5: byL.setdefault(len(x), []).append(int((x[5:] == x[:-5]).sum()) / (len(x) - 5))
num = den = 0
for l in range(6, 20):
    if l in byL:
        cnt = (L == l).sum() * (l - 5); num += cnt * np.mean(byL[l]); den += cnt
print(f"  weighted English rate {100*num/den:.2f} %  (per length: " + ", ".join(f"{l}:{100*np.mean(byL[l]):.1f}" for l in range(6, 14) if l in byL) + ")")
for d in (1, 2, 3, 4, 6, 7):
    e = n = 0
    for x in tw:
        if len(x) > d: e += int((x[d:] == x[:-d]).sum()); n += len(x) - d
    print(f"   English d={d}: {100*e/n:.2f} %")

print("\n4. c[j+5]-c[j] mod 29 histogram inside words")
def dh(wl):
    h = np.zeros(29, int)
    for x in wl:
        if len(x) > 5: h += np.bincount((x[5:] - x[:-5]) % 29, minlength=29)
    return h
he, ho = dh(ev), dh(od)
print("  delta: " + " ".join(f"{k:4d}" for k in range(29)))
print("  even : " + " ".join(f"{v:4d}" for v in he))
print("  odd  : " + " ".join(f"{v:4d}" for v in ho))
print(f"  even: delta 0 {he[0]}, +-1 {he[1]+he[28]}, mean of others {he[1:].mean():.1f}; odd: delta 0 {ho[0]}, +-1 {ho[1]+ho[28]}, mean of others {ho[1:].mean():.1f}")
ex = ho.sum() / 29
chi = ((ho - ex) ** 2 / ex).sum(); print(f"  odd chi2 (28 df) vs flat: {chi:.1f};  even chi2: {((he - he.sum()/29)**2/(he.sum()/29)).sum():.1f}")
par = lambda h: (h[0::2].sum(), h[1::2].sum())
print(f"  even-delta/odd-delta counts: even words {par(he)}, odd words {par(ho)}")
