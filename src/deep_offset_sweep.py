"""Deep-offset sweep: number streams at every offset 0..20000, forwards and
backwards, 4 sign/atbash variants, on the first 60 runes of every unsolved page.
Score = English bigram log-likelihood of two 30-rune halves; the second half may
slip by 0-2 key positions (repeat-skip rule). Control: 'An End' page."""
import sys, os, math
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as win
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
from fingerprint import english_corpus

N, H, MAXOFF = 29, 30, 20000
corpus = english_corpus(60000)
A = np.full((N, N), 0.5)
for a, b in zip(corpus, corpus[1:]):
    A[a, b] += 1
LOGA = np.log(A / A.sum(1, keepdims=True))

LIM = 330000
sieve = np.ones(LIM, dtype=bool); sieve[:2] = False
for i in range(2, int(LIM ** 0.5) + 1):
    if sieve[i]:
        sieve[i * i::i] = False
PR = np.nonzero(sieve)[0][:MAXOFF + 200].astype(np.int64)
phi = np.arange(MAXOFF + 300, dtype=np.int64)
for p in range(2, MAXOFF + 300):
    if phi[p] == p:
        phi[p::p] -= phi[p::p] // p
comp = np.nonzero(~sieve[4:])[0][:MAXOFF + 200] + 4
STREAMS = {
    "primes": PR, "primes-1 (totient)": PR - 1, "primes+1": PR + 1,
    "phi(n)": phi[1:MAXOFF + 201], "prime gaps": np.diff(PR), "n": np.arange(MAXOFF + 200),
    "composites": comp, "p_n + n": PR + np.arange(len(PR)), "p_n - n": PR - np.arange(len(PR)),
    "p_n * n": PR * np.arange(len(PR)), "p_n^2": PR * PR, "cumsum primes": np.cumsum(PR),
    "phi(p_n - 1)": phi[np.minimum(PR - 1, MAXOFF + 299)] if PR.max() < MAXOFF + 300 else None,
}
STREAMS = {k: (v % N) for k, v in STREAMS.items() if v is not None}


def bscore(P):
    return LOGA[P[:, :-1], P[:, 1:]].sum(1)


def sweep(c):
    """c: first 60 runes. Returns best (score, description) over everything."""
    best = (-1e9, "")
    c1, c2 = c[:H], c[H:2 * H]
    for name, st in STREAMS.items():
        for direction in (1, -1):
            s = st if direction == 1 else st[::-1]
            W = win(s, H)
            for sign in (1, -1):
                for atb in (0, 1):
                    P1 = (c1[None, :] - sign * W) % N
                    P2 = (c2[None, :] - sign * W) % N
                    if atb:
                        P1, P2 = N - 1 - P1, N - 1 - P2
                    s1, s2 = bscore(P1), bscore(P2)
                    n = len(s1) - H - 2
                    tot = s1[:n] + np.maximum(np.maximum(s2[H:H + n], s2[H + 1:H + 1 + n]), s2[H + 2:H + 2 + n])
                    o = int(tot.argmax())
                    if tot[o] > best[0]:
                        best = (float(tot[o]), f"{name} dir={direction:+d} off={o} sign={sign:+d} atb={atb}: {lp.to_latin(list(P1[o]))}")
    return best


if __name__ == "__main__":
    eng = [LOGA[corpus[i:i + H - 1], corpus[i + 1:i + H]].sum() * 2 for i in range(0, 20000, 60)]
    print(f"English 60-rune score: {np.mean(eng):.0f} ± {np.std(eng):.0f};  {len(STREAMS)} streams x 2 directions x 4 variants x {MAXOFF} offsets")
    jobs = [(16, 1, S[16].split('%')[1])] + [(k, j, pg) for k in range(7, 16) for j, pg in enumerate(S[k].split('%')) if len(lp.idx(pg)) >= 60]
    for k, j, pg in jobs:
        c = np.array(lp.idx(pg)[:60])
        if k == 16:
            c = np.array([x for x in lp.idx(pg) if True][:60])
        sc, desc = sweep(c)
        print(f"sec {k:2d} page {j:2d}: best {sc:7.1f}  {desc[:110]}")
        sys.stdout.flush()
