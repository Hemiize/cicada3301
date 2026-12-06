"""Decode a digit-key candidate: section, f name (n^3 or p_n*rev), order, stream offset, sign."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
import digit_key_sweep as DK
import section_sweep as SS
N = 29
sec, off, sign = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
n = np.arange(1, 9001).astype(object)
if sys.argv[4] == "n3":
    f = n ** 3
else:
    PRm = np.array(lp.primes(40000)[:9000], dtype=object); f = np.array([int(str(int(p))[::-1]) * int(p) for p in PRm], dtype=object)
E = DK.digits(f, "low first")
c, idx, place = SS.DATA[sec]
key = E[off + idx["A"]]
p = (c + sign * key) % N
t = np.bincount(p, minlength=N); m = len(p)
print(f"section {sec}: IoC x 29 = {29 * (t * (t - 1)).sum() / (m * (m - 1)):.3f} (English about 1.7, random 1.0); key value counts max/min {np.bincount(key, minlength=N).max()}/{np.bincount(key, minlength=N).min()}")
print(" ".join(lp.LAT[x] for x in p[:70]))
