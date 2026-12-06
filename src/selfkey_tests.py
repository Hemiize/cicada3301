"""Ciphertext as its own key: IoC of c[i] -/+ c[i-L] for every lag, and of
A[i] -/+ B[i+shift] for every pair of sections (solved cipher sections included
as partners) at every shift. English-like would be ~1.7; random 1.0."""
import sys, os, math
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
N = 29

def ioc(x):
    n = len(x); cnt = np.bincount(x, minlength=N)
    return (cnt * (cnt - 1)).sum() / (n * (n - 1)) * N

secs = {k: np.array(lp.idx(S[k])) for k in range(0, 18) if len(lp.idx(S[k])) > 80}
U = np.concatenate([secs[k] for k in range(7, 16) if k in secs])
res = []
for L in range(1, 6001):
    for nm, d in (("-", (U[L:] - U[:-L]) % N), ("+", (U[L:] + U[:-L]) % N)):
        n = len(d); z = (ioc(d) - 1) / math.sqrt(2 * 28 / n ** 2 * n / 1) * math.sqrt(1) if False else (ioc(d) - 1) * n / math.sqrt(2 * 28 * 29 / 29) / math.sqrt(1)
        res.append((ioc(d), L, nm, n))
res.sort(reverse=True)
print("self lag test, lags 1..6000: top", [(round(v, 3), L, nm, n) for v, L, nm, n in res[:4]], " lowest", [(round(v, 3), L, nm) for v, L, nm, n in res[-2:]])
sd = math.sqrt(2 * 28) / 12000
print("  (1 sigma for ~12000 runes is about %.4f; lag 1 '-' is high only because of the missing doubles)" % sd)
best = []; tests = 0
keys = sorted(secs)
for ai, a in enumerate(keys):
    for b in keys[ai + 1:]:
        if a < 7 and b < 7 or (a > 15 and b > 15):
            continue
        if not (7 <= a <= 15 or 7 <= b <= 15):
            continue
        A, B = secs[a], secs[b]
        for sh in range(-(len(B) - 120), len(A) - 120):
            lo, hi = max(0, sh), min(len(A), sh + len(B))
            x, y = A[lo:hi], B[lo - sh:hi - sh]
            n = hi - lo
            for nm, d in (("-", (x - y) % N), ("+", (x + y) % N)):
                v = ioc(d); z = (v - 1) * n / math.sqrt(56)
                best.append((z, round(v, 3), a, b, sh, nm, n)); tests += 1
best.sort(reverse=True)
print(f"section-pair key test, {tests} alignments: top by z", best[:4])
print("  chance maximum about z=+%.1f; English-like would be z = 0.7*n/7.5 (e.g. +90 for 1000 runes)" % math.sqrt(2 * math.log(tests)))
