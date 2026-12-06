"""Shift-invariant deep sweep, two further cipher shapes:
 A. difference domain  p_i = +-(c_i - c_(i-1)) +- stream_i + t   (ciphertext autokey + stream)
 B. multiplicative key p_i = +-c_i * stream_i^(+-1) + t          (stream values never 0 mod 29 for primes)
Same streams/offsets/directions as shift_sweep. Controls are synthetic encryptions
of the 'An End' plaintext."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
from shift_sweep import STREAMS, LT, N, L, win

INV = np.array([0] + [pow(a, -1, N) for a in range(1, N)])


def best_of(P, tag, best):
    flat = P[:, :-1] * N + P[:, 1:]
    for t in range(N):
        sc = LT[t][flat].sum(1)
        o = int(sc.argmax())
        if sc[o] > best[0]:
            best = (float(sc[o]), f"{tag} off={o} shift={t}: {lp.to_latin(list((P[o] + t) % N))[:64]}")
    return best


def sweep(c):
    """c: L+1 runes."""
    d = (c[1:] - c[:-1]) % N
    c0 = c[1:]
    bestA = bestB = (-1e9, "")
    for name, st in STREAMS.items():
        for direction in (1, -1):
            W = win(st if direction == 1 else st[::-1], L)
            for cs in (1, -1):
                for ss in (1, -1):
                    bestA = best_of((cs * d[None, :] + ss * W) % N, f"A {name} dir={direction:+d} d{cs:+d} s{ss:+d}", bestA)
                for nm, M in (("*s", W), ("/s", INV[W])):
                    bestB = best_of((cs * c0[None, :] * M) % N, f"B {name} dir={direction:+d} c{cs:+d}{nm}", bestB)
    return bestA, bestB


if __name__ == "__main__":
    from solved import run as _r  # noqa
    import solved
    # plaintext of An End: decrypt with primes-1 (F not skipped handling is approximate: use first 61 runes, key index runs on all)
    ae = np.array(lp.idx(S[16].split('%')[1])[:L + 1])
    pr = STREAMS["primes"]
    # crude plaintext (ignoring F-skips, good enough as English-like control text is taken from corpus instead)
    from fingerprint import english_corpus
    eng = np.array(english_corpus(3000)[1000:1000 + L + 1])
    # control A: c_i = c_(i-1) + p_i + prime_(i+777) + 5
    k = pr[777:777 + L + 1]
    cA = np.zeros(L + 1, dtype=np.int64)
    for i in range(1, L + 1):
        cA[i] = (cA[i - 1] + eng[i] + k[i - 1] + 5) % N
    # control B: c_i = (p_i + 9) * prime_(i+4321)
    k = pr[4321:4321 + L]
    cB = np.concatenate([[0], ((eng[1:] + 9) * k) % N])
    a, _ = sweep(cA); print(f"control A: {a[0]:.1f}  {a[1]}")
    _, b = sweep(cB); print(f"control B: {b[0]:.1f}  {b[1]}")
    sys.stdout.flush()
    for kk in range(7, 16):
        pgs = [pg for pg in S[kk].split('%') if len(lp.idx(pg)) >= L + 1]
        for j, pg in enumerate(pgs[:2]):
            a, b = sweep(np.array(lp.idx(pg)[:L + 1]))
            print(f"sec {kk:2d} page#{j}: A {a[0]:7.1f} {a[1][:105]}\n               B {b[0]:7.1f} {b[1][:105]}")
            sys.stdout.flush()
