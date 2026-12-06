"""Order-3 linear recurrences over GF(29) as key stream:
k_n = a k_(n-1) + b k_(n-2) + d k_(n-3) mod 29, all coefficients (d != 0) and all
29^3 initial states (so any key offset is covered). Order <= 2 is already ruled
out statistically. Usage: lfsr3_attack.py a_lo a_hi"""
import sys, os, time
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
from prng_attack import score_block, STARTS, K, N
from fingerprint import english_corpus

ENG = np.array(english_corpus(2000)[700:760])
s0, s1, s2 = np.meshgrid(np.arange(N), np.arange(N), np.arange(N), indexing="ij")
s0, s1, s2 = s0.ravel(), s1.ravel(), s2.ravel()


def rows(a, b, d):
    R = np.empty((N ** 3, K), dtype=np.int64)
    R[:, 0], R[:, 1], R[:, 2] = s0, s1, s2
    for j in range(3, K):
        R[:, j] = (a * R[:, j - 1] + b * R[:, j - 2] + d * R[:, j - 3]) % N
    return R


if __name__ == "__main__":
    lo, hi = int(sys.argv[1]), int(sys.argv[2])
    # self-test
    R = rows(1, 1, 1)
    saved = STARTS[0]; STARTS[0] = (99, (ENG + R[7777, :60]) % N)
    b, _ = score_block(R); STARTS[0] = saved
    print(f"self-test (tribonacci, state 7777): score {b[7777]:.0f}, best other {np.delete(b, 7777).max():.0f}"); sys.stdout.flush()
    t = time.time(); best = (-1e9, ""); n = 0
    for a in range(lo, hi):
        for bb in range(N):
            for d in range(1, N):
                sc, info = score_block(rows(a, bb, d)); n += len(sc)
                i = int(sc.argmax())
                if sc[i] > best[0]:
                    best = (float(sc[i]), f"a={a} b={bb} d={d} state=({s0[i]},{s1[i]},{s2[i]}) section {STARTS[info[i] // 2][0]} sign {'+-'[info[i] % 2]}")
        print(f"a={a} done: {n} candidates so far, best {best[0]:.0f} at {best[1]}  [{time.time()-t:.0f}s]"); sys.stdout.flush()
