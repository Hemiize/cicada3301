"""Cipher-autokey with a long primer: c_i = p_i +- c_(i-L).  Then c_i -+ c_(i-L) is the
plaintext itself (IoC 1.75).  IoC z-score of the lag-L difference and sum for every
L = 1..4000, inside each section and over the whole text."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
N = 29
secs = {k: np.array(lp.idx(S[k])) for k in (7, 8, 9, 11, 12, 13, 14, 15)}
whole = np.concatenate([np.array(lp.idx(S[k])) for k in range(7, 16)])
def zs(c, maxlag):
    out = []
    for L in range(1, min(maxlag, len(c) - 200) + 1):
        for sign in (-1, 1):
            r = (c[L:] + sign * c[:-L]) % N
            f = np.bincount(r, minlength=N).astype(float); n = len(r)
            co = (f * (f - 1) / 2).sum(); pairs = n * (n - 1) / 2
            out.append(((co - pairs / N) / np.sqrt(pairs * 28 / 841), L, sign))
    return out
res = zs(whole, 4000)
res.sort(reverse=True)
print("whole text, largest z:", [(round(float(z), 2), L, "sum" if s == 1 else "diff") for z, L, s in res[:6]])
print("   lag 1 (doubles deficit makes the difference non-flat):", [(round(float(z), 2), L, s) for z, L, s in res if L == 1])
for k, c in secs.items():
    r = zs(c, 4000); r.sort(reverse=True)
    print(f"sec {k}: largest z", [(round(float(z), 2), L, "sum" if s == 1 else "diff") for z, L, s in r[:4]])
print("English plaintext would give z = 0.0985 * n (about 72 for 729 runes, 1,270 for the whole text)")
