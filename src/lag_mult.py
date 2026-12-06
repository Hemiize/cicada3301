"""Weight-2 linear relations in the key over GF(29): k_(i+L) = m * k_i + const, as for any
geometric key a*g^i + b and for linear recurrences whose roots satisfy alpha^L = m (order 2:
L = 30, order 3: L = 871).  Then c_(i+L) - m*c_i = p_(i+L) - m*p_i + const has an index of
coincidence near 1.02.  All L up to 4000, all multipliers m = 1..28, whole text (inside
sections only) and every section."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
from fingerprint import english_corpus
N = 29
secs = {k: np.array(lp.idx(S[k])) for k in (7, 8, 9, 11, 12, 13, 14, 15)}
M = np.arange(1, N)[:, None]


def zrow(pairs_a, pairs_b):
    """pairs_a = c_(i+L), pairs_b = c_i (concatenated over sections). z for every m."""
    r = (pairs_a[None, :] - M * pairs_b[None, :]) % N
    n = r.shape[1]
    h = np.bincount((r + (np.arange(N - 1) * N)[:, None]).ravel(), minlength=(N - 1) * N).reshape(N - 1, N).astype(np.float64)
    co = ((h * h).sum(1) - n) / 2; pairs = n * (n - 1) / 2
    return (co - pairs / N) / np.sqrt(pairs * 28 / 841)


def scan(parts, maxlag, label):
    best = []
    for L in range(1, maxlag + 1):
        a = np.concatenate([c[L:] for c in parts if len(c) > L + 50] or [np.zeros(0, dtype=np.int64)])
        b = np.concatenate([c[:-L] for c in parts if len(c) > L + 50] or [np.zeros(0, dtype=np.int64)])
        if len(a) < 300:
            break
        z = zrow(a, b)
        if L == 1:
            z[0] = 0          # m = 1, L = 1 is the doubles deficit
        m = int(z.argmax()); best.append((float(z[m]), L, m + 1, len(a)))
    best.sort(reverse=True)
    print(f"{label}: " + "; ".join(f"z={z:.2f} L={L} m={m} n={n}" for z, L, m, n in best[:5])); sys.stdout.flush()
    return best[0][0]


# control: English under k_i = 5 * 7^i + 3 (mod 29)
eng = np.array(english_corpus(20000)[2000:2000 + 1500])
k = (5 * np.array([pow(7, i, N) for i in range(1500)]) + 3) % N
scan([(eng + k) % N], 60, "control (1,500 runes, key 5*7^i + 3)")
rng = np.random.default_rng(2)
scan([rng.integers(0, N, len(c)) for c in secs.values()], 4000, "random text, all sections together")
scan(list(secs.values()), 4000, "real text, all sections together")
for kk, c in secs.items():
    scan([c], min(4000, len(c) - 300), f"sec {kk}")
