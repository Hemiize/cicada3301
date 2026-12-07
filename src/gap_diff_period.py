"""Gap 3 from the comparison with open-liber-primus: a repeating key applied to the differences
of neighbouring runes (chain + key), one section at a time.  Their simulation leaves this class
open on sections 8, 14 and 15.  Test: differences d_i = c_i - c_(i-1) mod 29, coincidence index
by period 1..120 inside each section (mean over the columns), z against the same section with
its differences shuffled (keeps the missing zero), largest z over the periods compared with the
shuffles' own largest.  Control: Emerson, chain + random key of length 37 with the doubles rule,
at each section's length."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK, agx_lib
N = 29
Ly = CK.layout(); c = Ly["c"].astype(int); sec = Ly["sec"]
rng = np.random.default_rng(9)
E = np.concatenate(agx_lib.english_tokens()[:30000]).astype(int)
PMAX = 120


def prof(d):
    m = len(d); out = np.zeros(PMAX + 1)
    for p in range(1, PMAX + 1):
        tot = 0.0; pairs = 0.0
        for k in range(p):
            v = d[k::p]; cnt = np.bincount(v, minlength=N); tot += (cnt * (cnt - 1)).sum(); pairs += len(v) * (len(v) - 1)
        out[p] = tot / max(pairs, 1) * N
    return out


def test(d, K=200):
    r = prof(d); nul = np.array([prof(rng.permutation(d)) for _ in range(K)]); z = (r - nul.mean(0)) / (nul.std(0) + 1e-12); z[0] = 0
    zn = (nul - nul.mean(0)) / (nul.std(0) + 1e-12); mx = zn[:, 1:].max(1); p = int(np.argmax(z))
    return z[p], p, mx.mean(), mx.std(), float(np.mean(mx >= z[p])), z


print("section: largest z over periods 1-120 (period) | shuffled differences' own largest | share >= real | z at periods 13, 26, 37")
for s in np.unique(sec):
    x = c[sec == s]
    if len(x) < 300: continue
    d = (x[1:] - x[:-1]) % N; zb, p, m, sd, sh, z = test(d)
    print(f"   section {s:2d} ({len(x):4d} runes): {zb:+.2f} (period {p:3d}) | {m:.2f} +- {sd:.2f} | {sh:.3f} | {z[13]:+.1f} {z[26]:+.1f} {z[37]:+.1f}")
print("controls: Emerson, chain + key of length 37, doubles redrawn with probability 0.81")
t = 0
for s in np.unique(sec):
    ln = int((sec == s).sum())
    if ln < 300: continue
    p = E[t:t + ln]; t += ln; key = rng.integers(0, N, 37); y = np.zeros(ln, int); y[0] = p[0]
    for i in range(1, ln):
        st = (p[i] + key[i % 37]) % N
        if st == 0 and rng.random() < 0.81: st = int(rng.integers(1, N))
        y[i] = (y[i - 1] + st) % N
    d = (y[1:] - y[:-1]) % N; zb, pp, m, sd, sh, z = test(d, K=60)
    print(f"   length {ln:4d}: {zb:+.2f} (period {pp:3d}) | {m:.2f} +- {sd:.2f} | {sh:.3f} | doubles {int((d == 0).sum())}")
