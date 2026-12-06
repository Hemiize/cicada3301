"""Context of the 86 doubles in the cipher text itself: distribution of the runes and
differences around a double, against all positions (Monte-Carlo p-values)."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S

N = 29
rng = np.random.default_rng(7)
C = [np.array(lp.idx(S[k])) for k in range(7, 16)]
res = []
for name, fn in (
    ("rune two before (c_(i-2))", lambda c, i: c[i - 2]),
    ("rune three before", lambda c, i: c[i - 3]),
    ("rune after (c_(i+1))", lambda c, i: c[i + 1]),
    ("rune two after", lambda c, i: c[i + 2]),
    ("difference c_(i-1) - c_(i-2)", lambda c, i: (c[i - 1] - c[i - 2]) % N),
    ("difference c_(i+1) - c_i", lambda c, i: (c[i + 1] - c[i]) % N),
    ("difference c_(i-2) - c_(i-3)", lambda c, i: (c[i - 2] - c[i - 3]) % N),
    ("difference c_(i+2) - c_(i+1)", lambda c, i: (c[i + 2] - c[i + 1]) % N),
    ("sum c_(i-2) + c_(i+1)", lambda c, i: (c[i - 2] + c[i + 1]) % N),
    ("c_(i+1) - c_(i-2)", lambda c, i: (c[i + 1] - c[i - 2]) % N),
    ("ratio (c_(i+1)-c_i)/(c_(i-1)-c_(i-2))", lambda c, i: ((c[i + 1] - c[i]) * pow(int((c[i - 1] - c[i - 2]) % N), -1, N)) % N if (c[i - 1] - c[i - 2]) % N else -1),
):
    obs = np.zeros(N); allc = np.zeros(N)
    for c in C:
        for i in range(3, len(c) - 2):
            v = fn(c, i)
            if v < 0:
                continue
            allc[v] += 1
            if c[i] == c[i - 1]:
                obs[v] += 1
    exp = allc / allc.sum() * obs.sum()
    x = ((obs - exp) ** 2 / np.maximum(exp, 1e-9)).sum()
    sim = rng.multinomial(int(obs.sum()), allc / allc.sum(), size=20000)
    xs = ((sim - exp) ** 2 / np.maximum(exp, 1e-9)).sum(axis=1)
    p = float(np.mean(xs >= x))
    print(f"{name:42s} chi2 {x:5.1f}  p = {p:.3f}   zero count {int(obs[0])} (expected {exp[0]:.1f}); largest cell {int(obs.max())} at {int(obs.argmax())} (expected {exp[int(obs.argmax())]:.1f})")
