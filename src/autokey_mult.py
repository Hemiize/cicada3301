"""Plaintext autokey with a multiplier and any primer length: c_i = p_i + a * p_(i-L).
Undoing it with a zero primer gives x_i = p_i + (primer error) * (-a)^(i div L), so inside
one class (i mod L, (i div L) mod order(-a)) x is the plaintext plus a constant: the
coincidence rate inside the classes is the English one.  All a = 1..28, L = 1..200, every
section (the chain restarts with the section)."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
from fingerprint import english_corpus
N = 29
INV = [0] + [pow(x, N - 2, N) for x in range(1, N)]


def order(x):
    k, y = 1, x % N
    while y != 1:
        y = y * x % N; k += 1
    return k


def stats(c, L, a):
    """(coincidences, pairs) over all classes."""
    n = len(c); J = -(-n // L)
    pad = np.full(L * J, -1, dtype=np.int64); pad[:n] = c
    g = pad.reshape(J, L).T                       # (chain r, step j)
    b = (-a) % N; bi = INV[b]
    wj = np.array([pow(bi, j, N) for j in range(J)]); pj = np.array([pow(b, j, N) for j in range(J)])
    valid = g >= 0
    Y = np.cumsum(np.where(valid, g, 0) * wj[None, :], axis=1) % N
    x = (Y * pj[None, :]) % N
    od = order(b)
    cls = (np.arange(L)[:, None] * od + (np.arange(J) % od)[None, :])
    ncls = L * od
    h = np.bincount((cls * N + x)[valid], minlength=ncls * N).reshape(ncls, N).astype(np.float64)
    m = h.sum(1)
    return float((h * (h - 1) / 2).sum()), float((m * (m - 1) / 2).sum())


def scan(parts, label, maxL=200):
    best = []
    for L in range(1, maxL + 1):
        for a in range(1, N):
            co = pr = 0.0
            for c in parts:
                x, y = stats(c, L, a); co += x; pr += y
            if pr > 200:
                best.append(((co - pr / N) / np.sqrt(pr * 28 / 841), L, a, int(pr)))
    best.sort(reverse=True)
    print(f"{label}: " + "; ".join(f"z={z:.2f} L={L} a={a} pairs={p}" for z, L, a, p in best[:5])); sys.stdout.flush()


eng = np.array(english_corpus(20000)[7000:7000 + 1500])
rng = np.random.default_rng(12)
L0, a0 = 17, 5
p = eng.copy(); prim = rng.integers(0, N, L0)
ext = np.concatenate([prim, p])
ct = (p + a0 * ext[:len(p)]) % N
scan([ct], f"control (1,500 runes, c_i = p_i + {a0} * p_(i-{L0}), random primer)", 40)
secs = [np.array(lp.idx(S[k])) for k in (7, 8, 9, 11, 12, 13, 14, 15)]
scan([rng.integers(0, N, len(c)) for c in secs], "random text")
scan(secs, "real text, all sections")
