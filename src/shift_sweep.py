"""Shift-invariant deep sweep: plaintext = (+-c +- stream + t) mod 29 for all 29
shifts t, every stream offset, forwards and backwards, on the first 60 runes of
24 pages (first three pages of each unsolved section). Control: 'An End' page
encrypted form with an extra hidden shift."""
import sys, os, math
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as win
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
from fingerprint import english_corpus

N, L, MAXOFF = 29, 60, 20000
corpus = english_corpus(60000)
A = np.full((N, N), 0.5)
for a, b in zip(corpus, corpus[1:]):
    A[a, b] += 1
LOGA = np.log(A / A.sum(1, keepdims=True)).astype(np.float32)
idx = np.arange(N)
LT = np.stack([LOGA[np.ix_((idx + t) % N, (idx + t) % N)].ravel() for t in range(N)])  # LT[t][a*29+b]

LIM = 400000
sieve = np.ones(LIM, dtype=bool); sieve[:2] = False
for i in range(2, int(LIM ** 0.5) + 1):
    if sieve[i]:
        sieve[i * i::i] = False
PRall = np.nonzero(sieve)[0].astype(np.int64)
M = MAXOFF + 200
PR = PRall[:M]
nn = np.arange(1, M + 1, dtype=np.int64)
phi = np.arange(LIM, dtype=np.int64)
for p in PRall:
    phi[p::p] -= phi[p::p] // p
sig = np.zeros(M + 1, dtype=np.int64)
for d in range(1, M + 1):
    sig[d::d] += d
omega = np.zeros(LIM, dtype=np.int64)
for p in PRall[PRall < 700]:
    omega[p::p] += 1
semip = np.array([n for n in range(4, 90000) if (lambda n: sum(1 for _ in [0]))(n)], dtype=np.int64)[:0]
# semiprimes via smallest prime factor
spf = np.zeros(120000, dtype=np.int64)
for p in PRall[PRall < 120000][::-1]:
    spf[p::p] = p
sp = [n for n in range(4, 120000) if spf[n] != n and sieve[n // spf[n]]]
twin = [p for p in PRall[:-1] if sieve[p + 2]]
sophie = [p for p in PRall if 2 * p + 1 < LIM and sieve[2 * p + 1]]
sqfree = [n for n in range(1, 40000) if all(n % (q * q) for q in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193, 197, 199))]
STREAMS = {
    "primes": PR, "phi(n)": phi[1:M + 1], "sigma(n)": sig[1:], "prime gaps": np.diff(PRall[:M + 1]),
    "p_n + n": PR + nn, "p_n - n": PR - nn, "p_n * n": PR * nn, "p_n^2": PR * PR, "p_n^3": PR ** 3,
    "cumsum primes": np.cumsum(PR), "cumsum phi(n)": np.cumsum(phi[1:M + 1]), "cumsum gaps^2": np.cumsum(np.diff(PRall[:M + 1]) ** 2),
    "super-primes p_p": PRall[PRall[:3200] - 1], "primes with prime index + n": PRall[PRall[:3200] - 1] + np.arange(3200),
    "semiprimes": np.array(sp[:M]), "twin primes": np.array(twin[:M]), "sophie germain": np.array(sophie[:M]),
    "squarefree": np.array(sqfree[:M]), "phi(p_n - 1)": phi[PR - 1], "phi(p_n + 1)": phi[PR + 1],
    "p_n * p_(n+1)": PRall[:M] * PRall[1:M + 1], "p_(n+1)^2 - p_n^2": PRall[1:M + 1] ** 2 - PRall[:M] ** 2,
    "composites": np.nonzero(~sieve[4:])[0][:M] + 4, "p_n mod n": PR % nn, "n-th prime of form 29k+r order": np.argsort(PR % 29, kind="stable")[:M],
    "p_(2n)": PRall[::2][:M], "p_(n^2)": PRall[(np.arange(1, 180) ** 2) - 1],
}
try:
    from stream_sweep import STREAMS as B29
    for k in ("pi b29", "e b29", "ln2 b29", "sqrt2 b29", "sqrt3 b29", "sqrt5 b29", "phi b29", "sqrt3301 b29", "1/3301 b29"):
        STREAMS[k] = np.array(B29[k], dtype=np.int64)
except Exception as ex:
    print("base-29 constants unavailable:", ex)
STREAMS = {k: (np.asarray(v) % N).astype(np.int64) for k, v in STREAMS.items() if len(v) >= L + 5}


def sweep(c):
    best = (-1e9, "")
    for name, st in STREAMS.items():
        for direction in (1, -1):
            W = win(st if direction == 1 else st[::-1], L)
            for cs in (1, -1):
                for ss in (1, -1):
                    P = (cs * c[None, :] + ss * W) % N
                    flat = P[:, :-1] * N + P[:, 1:]
                    for t in range(N):
                        sc = LT[t][flat].sum(1)
                        o = int(sc.argmax())
                        if sc[o] > best[0]:
                            best = (float(sc[o]), f"{name} dir={direction:+d} off={o} c{cs:+d} s{ss:+d} shift={t}: {lp.to_latin(list((P[o] + t) % N))[:70]}")
    return best


if __name__ == "__main__":
    print(len(STREAMS), "streams:", ", ".join(f"{k}({len(v)})" for k, v in STREAMS.items()))
    # control: An End page, re-encrypted as c' = 24 - c (negation + shift hides it from the earlier sweeps)
    ae = np.array(lp.idx(S[16].split('%')[1])[:L])
    sc, d = sweep((24 - ae) % N)
    print(f"control (An End, negated and shifted by 24): best {sc:.1f}  {d}")
    sys.stdout.flush()
    jobs = []
    for k in range(7, 16):
        pgs = [pg for pg in S[k].split('%') if len(lp.idx(pg)) >= L]
        for j, pg in enumerate(pgs[:3]):
            jobs.append((k, j, pg))
    for k, j, pg in jobs:
        sc, d = sweep(np.array(lp.idx(pg)[:L]))
        print(f"sec {k:2d} page#{j}: best {sc:7.1f}  {d[:120]}")
        sys.stdout.flush()
