"""Null for 'two sections peak at the same lag L' in the progressive-key scan:
T2 = max over L of the second-largest section z (best v per section and L)."""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
sys.stdout.reconfigure(encoding="utf-8")
import prog_key_scan as q
seed = int(sys.argv[1]); nsim = int(sys.argv[2])
rng = np.random.default_rng(5000 + seed)

def stat(secs):
    byL = {}
    mx = -9
    for k, c in secs.items():
        for z, L, v, g, p, j in q.scan(c):
            byL.setdefault(L, []).append(z); mx = max(mx, z)
    t2, Lb = max((sorted(v)[-2], L) for L, v in byL.items() if len(v) >= 2)
    return mx, t2, Lb

if seed == 0:
    print("real: T1 = %.2f, T2 = %.2f at L = %d" % stat(q.real)); sys.stdout.flush()
for s in range(nsim):
    print("sim %d: T1 = %.2f, T2 = %.2f at L = %d" % ((s,) + stat({k: q.fake(len(c), rng) for k, c in q.real.items()}))); sys.stdout.flush()
