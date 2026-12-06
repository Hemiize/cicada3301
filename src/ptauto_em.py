"""Plaintext autokey with arbitrary table h, c[i] = p[i] + h(p[i-1]) (optionally + s[i]),
solved by EM on a hidden Markov model (English bigram transitions, noisy emission)."""
import sys, os, random
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
from fingerprint import english_corpus

N = 29
corpus = english_corpus(60000)
A = np.full((N, N), 0.5)
for a, b in zip(corpus, corpus[1:]):
    A[a, b] += 1
A /= A.sum(1, keepdims=True)
pi0 = np.bincount(corpus, minlength=N) + 1.0
pi0 /= pi0.sum()


def em(c, h, eps):
    n = len(c)
    E = np.empty((n, N, N))
    for i in range(n):
        E[i] = eps / (N - 1)
        E[i][np.arange(N), (c[i] - h) % N] = 1 - eps
    al = np.empty((n, N)); be = np.ones((n, N))
    al[0] = pi0
    for i in range(1, n):
        v = al[i - 1] @ (A * E[i]); al[i] = v / v.sum()
    for i in range(n - 2, -1, -1):
        v = (A * E[i + 1]) @ be[i + 1]; be[i] = v / v.sum()
    M = np.zeros((N, N))  # M[a, s]
    ll = 0.0
    for i in range(1, n):
        xi = al[i - 1][:, None] * A * E[i] * be[i][None, :]
        xi /= xi.sum()
        # s = c[i] - b
        for b in range(N):
            M[:, (c[i] - b) % N] += xi[:, b]
    newh = M.argmax(1)
    post = al * be
    return newh, post.argmax(1)


def solve(c, restarts=6, seed=0):
    rnd = random.Random(seed)
    best = (-1e18, None, None)
    for r in range(restarts):
        h = np.array([rnd.randrange(N) for _ in range(N)])
        for eps in (0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.05, 0.05):
            h, p = em(c, h, eps)
        # exact decrypt with this h from the posterior start
        pt, prev = [], int(p[0])
        pt.append(prev)
        for x in c[1:]:
            y = (x - h[prev]) % N; pt.append(y); prev = y
        sc = sum(np.log(A[a, b]) for a, b in zip(pt, pt[1:])) / (len(pt) - 1)
        if sc > best[0]:
            best = (sc, h, pt)
    return best


if __name__ == "__main__":
    eng = sum(np.log(A[a, b]) for a, b in zip(corpus[:2000], corpus[1:2001])) / 2000
    print(f"bigram log-score: English {eng:.3f}, random {np.log(1/29):.3f}")
    p = corpus[40000:40800]
    rnd = random.Random(7)
    hh = np.array([rnd.randrange(N) for _ in range(N)])
    c, prev = [], 3
    for y in p:
        c.append(int((y + hh[prev]) % N)); prev = y
    sc, h, pt = solve(c)
    print(f"control: score {sc:.3f}, plaintext recovered {np.mean(np.array(pt) == np.array(p)):.0%}, h entries right {np.mean(h == hh):.0%}: {lp.to_latin(pt[:50])}")
    sys.stdout.flush()
    if "--control-only" in sys.argv:
        sys.exit()
    for k in range(7, 16):
        c = lp.idx(S[k])[:800]
        sc, h, pt = solve(c)
        print(f"sec {k:2d}: score {sc:.3f}  {lp.to_latin(pt[:60])}")
        sys.stdout.flush()
