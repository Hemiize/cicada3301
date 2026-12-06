"""Null distribution for the lag statistics: random rune texts with the real section
lengths and the same doubles suppression.  T1 = largest z of any (section, lag, sign);
T3 = largest value, over (lag, sign), of the second-largest section z (two sections
agreeing on one lag)."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
N = 29
real = {k: np.array(lp.idx(S[k])) for k in (7, 8, 9, 11, 12, 13, 14, 15)}
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
nsim = int(sys.argv[2]) if len(sys.argv) > 2 else 40
rng = np.random.default_rng(seed)


def table(secs):
    T1 = -9; best = {}
    for k, c in secs.items():
        n = len(c)
        for L in range(2, n - 150):
            a, b = c[L:], c[:-L]
            m = n - L; pairs = m * (m - 1) / 2; sd = np.sqrt(pairs * 28 / 841)
            for sign in (-1, 1):
                f = np.bincount((a + sign * b) % N, minlength=N).astype(np.float64)
                z = (((f * f).sum() - m) / 2 - pairs / N) / sd
                best.setdefault((L, sign), []).append(z)
                if z > T1:
                    T1 = z
    T3 = max(sorted(v)[-2] for v in best.values() if len(v) >= 2)
    n37 = sum(1 for v in best.values() if sum(1 for z in v if z >= 3.7) >= 2)
    return T1, T3, n37


def fake(n):
    c = rng.integers(0, N, n)
    for i in range(1, n):
        if c[i] == c[i - 1] and rng.random() < 0.81:
            c[i] = (c[i] + rng.integers(1, N)) % N
    return c


if seed == 0:
    print("real text: T1 = %.2f, T3 = %.2f, lags where two sections reach 3.7: %d" % table(real)); sys.stdout.flush()
res = []
for s in range(nsim):
    res.append(table({k: fake(len(c)) for k, c in real.items()}))
    print("sim %d: T1 = %.2f, T3 = %.2f, pairs>=3.7: %d" % ((s,) + res[-1])); sys.stdout.flush()
