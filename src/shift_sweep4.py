"""Shift-invariant sweep, shape C: multiplicative key in the difference domain
  c_i = c_(i-1) + (p_i + a) * k_i   ->   p_i = +-(c_i - c_(i-1)) * k_i^(+-1) + t
(a doubled cipher rune then always decodes to the same plaintext rune).
Streams: the 36 of shift_sweep plus the function streams of shift_sweep3,
every offset, both directions, all 29 shifts."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
import shift_sweep as ss
from shift_sweep import LT, N, L, win
from shift_sweep2 import INV, best_of
import shift_sweep3 as s3


def sweep(c, streams):
    d = (c[1:] - c[:-1]) % N
    best = (-1e9, "")
    for name, st in streams.items():
        for direction in (1, -1):
            W = win(st if direction == 1 else st[::-1], L)
            for cs in (1, -1):
                for nm, Mx in (("*s", W), ("/s", INV[W])):
                    best = best_of((cs * d[None, :] * Mx) % N, f"C {name} dir={direction:+d} d{cs:+d}{nm}", best)
    return best


if __name__ == "__main__":
    funcs, _ = s3.build()
    streams = dict(ss.STREAMS); streams.update(funcs)
    # a key value of 0 cannot be inverted and decodes to a fixed rune; streams with many
    # zeros give long runs of one rune that score well by accident, so drop them
    dropped = [k for k, v in streams.items() if (v == 0).mean() > 0.06 or np.bincount(v, minlength=29).max() / len(v) > 0.08]
    # Collatz total stopping times have long runs of equal values (locally many zeros mod 29)
    dropped.append("Collatz steps")
    streams = {k: v for k, v in streams.items() if k not in dropped}
    print("dropped (more than 6 % zeros or one value above 8 %):", dropped)
    print(len(streams), "streams"); sys.stdout.flush()
    from fingerprint import english_corpus
    eng = np.array(english_corpus(3000)[1000:1000 + L + 1])
    k = streams["primes"][4321:4321 + L]
    cC = np.zeros(L + 1, dtype=np.int64)
    for i in range(1, L + 1):
        cC[i] = (cC[i - 1] + (eng[i] + 1) * k[i - 1]) % N
    b = sweep(cC, streams); print(f"control C: {b[0]:.1f}  {b[1]}"); sys.stdout.flush()
    for kk in range(7, 16):
        pgs = [pg for pg in S[kk].split('%') if len(lp.idx(pg)) >= L + 1]
        for j, pg in enumerate(pgs[:2]):
            b = sweep(np.array(lp.idx(pg)[:L + 1]), streams)
            print(f"sec {kk:2d} page#{j}: C {b[0]:7.1f} {b[1][:115]}"); sys.stdout.flush()
