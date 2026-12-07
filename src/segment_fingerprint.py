"""Fingerprint of each of the 14 titled segments on its own: doubles, index of coincidence,
best repeating-key period, autokey lags.  A short segment with a simple cipher of its own would be
diluted in every whole-section test made so far."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from solved import S
N = 29; rng = np.random.default_rng(2)
CUTS = {7: [0], 8: [0, 119, 812], 9: [0], 10: [0], 11: [0], 12: [0], 13: [0, 1433], 14: [0, 1468], 15: [0, 3008]}


def ioc(v):
    h = np.bincount(v, minlength=N).astype(float); n = h.sum()
    return (h * (h - 1)).sum() / (n * (n - 1)) * N if n > 1 else 0.0


def period_best(r, pmax):
    best = (-9, 0, 0)
    for p in range(1, pmax + 1):
        co = 0.0; pr = 0.0
        for j in range(p):
            h = np.bincount(r[j::p], minlength=N).astype(float); m = h.sum(); co += (h * (h - 1)).sum(); pr += m * (m - 1)
        if pr > 0:
            k = co / pr * N; z = (k - 1) / np.sqrt(2 * (N - 1) / pr)
            if z > best[0]:
                best = (z, p, k)
    return best


print("segment            runes  doubles (chance)  IoC x 29 (z)     steps IoC   best period 1-40 (z, shuffled max)   c_i - c_(i-g) best lag 1-20 (z)")
for k, cs in CUTS.items():
    r_all = np.array(lp.idx(S[k]), dtype=np.int64)
    for a, b in zip(cs, cs[1:] + [len(r_all)]):
        r = r_all[a:b]; n = len(r)
        if n < 30:
            print(f"sec {k:2d} from {a:4d}   {n:5d}  (too short)"); continue
        d = int((r[1:] == r[:-1]).sum()); i0 = ioc(r); z0 = (i0 - 1) / np.sqrt(2 * (N - 1) / (n * (n - 1)))
        st = (r[1:] - r[:-1]) % N; i1 = ioc(st[st > 0])
        pm = min(40, n // 6); zb, p, kk = period_best(r, pm)
        sh = [period_best(rng.permutation(r), pm)[0] for _ in range(40)]
        bl = max(((ioc((r[g:] - r[:-g]) % N) - 1) / np.sqrt(2 * (N - 1) / ((n - g) * (n - g - 1))), g) for g in range(1, 21))
        print(f"sec {k:2d} from {a:4d}   {n:5d}  {d:3d} ({n / N:5.1f})       {i0:.3f} ({z0:+.1f})    {i1:.3f}      period {p:2d}: {kk:.3f} (z {zb:+.1f}, shuffled {np.mean(sh):+.1f} to {max(sh):+.1f})      lag {bl[1]:2d} (z {bl[0]:+.1f})")
