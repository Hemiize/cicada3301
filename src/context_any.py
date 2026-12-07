"""Does a cipher rune (or its step) depend on two or three EARLIER CIPHER RUNES in any way at all?
For a key k_i = g(c_(i-a), c_(i-b)) or g(c_(i-a), c_(i-b), c_(i-d)) with any function g, the cipher rune
inside one context cell is the plaintext letter under one fixed substitution, so the index of
coincidence inside the cells is that of English (about 1.7 x flat) instead of 1.
Pairs: all a < b <= 16.  Triples: all a < b < d <= 9.  Target: c_i and step_i = c_i - c_(i-1).
The round-5 test covered only the two runes directly before."""
import sys, os, itertools
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from solved import S
from fingerprint import prose_corpus
N = 29
rng = np.random.default_rng(13)


def cell_ioc(ctx, tgt, ncell, skip0=False):
    """pooled coincidences inside cells: returns z, ratio to flat, pairs"""
    if skip0:
        m = tgt > 0; ctx = ctx[m]; tgt = tgt[m]; nt = 28
    else:
        nt = 29
    t = np.bincount(ctx * N + tgt, minlength=ncell * N).reshape(ncell, N).astype(float)
    n = t.sum(1); pairs = (n * (n - 1)).sum() / 2; co = (t * (t - 1)).sum() / 2
    ex = pairs / nt
    return (co - ex) / np.sqrt(ex * (1 - 1 / nt)), co / ex, pairs


def scan(texts, label):
    rows = []
    for lags in list(itertools.combinations(range(1, 17), 2)) + list(itertools.combinations(range(1, 10), 3)):
        mx = max(lags); C = []; T = []; St = []
        for r in texts:
            i = np.arange(mx, len(r)); ctx = np.zeros(len(i), dtype=np.int64)
            for g in lags:
                ctx = ctx * N + r[i - g]
            C.append(ctx); T.append(r[i]); St.append((r[i] - r[i - 1]) % N)
        C = np.concatenate(C); T = np.concatenate(T); St = np.concatenate(St); nc = N ** len(lags)
        z1, k1, p1 = cell_ioc(C, T, nc)
        rows.append((z1, f"c_i given c at {lags}", k1, p1))
        if 1 not in lags:
            z2, k2, p2 = cell_ioc(C, St, nc, skip0=True)
            rows.append((z2, f"step_i given c at {lags}", k2, p2))
    z = np.array([r[0] for r in rows]); rows.sort(reverse=True)
    zp = np.array([r[0] for r in rows if r[1].count(",") == 1]); zt = np.array([r[0] for r in rows if r[1].count(",") == 2])
    print(f"{label}: {len(rows)} tests; pairs of lags: mean z {zp.mean():+.2f}, sd {zp.std():.2f}, max {zp.max():+.2f}; triples: mean z {zt.mean():+.2f}, sd {zt.std():.2f}, max {zt.max():+.2f}")
    print("   largest: " + "; ".join(f"{nm}: {k:.3f} x flat on {int(p)} pairs (z {a:+.1f})" for a, nm, k, p in rows[:5]))
    # the doubles signature: lags containing 1 with target c_i see the missing doubles -> report those apart
    w1 = np.array([r[0] for r in rows if r[1].startswith("c_i") and "(1," in r[1]]); wo = np.array([r[0] for r in rows if not (r[1].startswith("c_i") and "(1," in r[1])])
    print(f"   contexts with lag 1 and target c_i (carry the missing doubles): mean z {w1.mean():+.2f}; all others: mean z {wo.mean():+.2f}, sd {wo.std():.2f}, max {wo.max():+.2f}")


if __name__ == "__main__":
    secs = [np.array(lp.idx(S[k]), dtype=np.int64) for k in range(7, 16)]
    scan(secs, "sections 7-15")
    eng = np.array(prose_corpus("runes", "train")[:12956], dtype=np.int64)
    T = rng.integers(0, N, (N, N)); T3 = rng.integers(0, N, (N, N, N))
    # control 1: c_i = p_i + g(c_(i-2), c_(i-5))
    c = list(rng.integers(0, N, 9))
    for p in eng:
        c.append((p + T[c[-2], c[-5]]) % N)
    scan([np.array(c)], "control: key = any function of c_(i-2), c_(i-5)")
    c = list(rng.integers(0, N, 9))
    for p in eng:
        c.append((p + T3[c[-1], c[-3], c[-4]]) % N)
    scan([np.array(c)], "control: key = any function of c_(i-1), c_(i-3), c_(i-4)")
    # control 3: multiplicative chain, key from c_(i-3), c_(i-7)
    T1 = rng.integers(1, N, (N, N)); c = list(rng.integers(0, N, 9))
    for p in eng:
        c.append((c[-1] + ((p + 1) % N) * T1[c[-3], c[-7]]) % N)
    scan([np.array(c)], "control: step = n(p) x any function of c_(i-3), c_(i-7)")
