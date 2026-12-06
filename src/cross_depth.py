"""Are two sections (or two stretches of different sections) under the same key stream, up
to a constant?  For every pair of sections A, B and every relative shift s the histogram
of A_i - B_(i+s) is formed over the overlap; the same key (plus a constant v) would put
about 6.5 % instead of 3.4 % on the value v.  Runes and differences.  Null: the same scan
with B replaced by a shuffled copy."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
N = 29
secs = {k: np.array(lp.idx(S[k])) for k in (7, 8, 9, 11, 12, 13, 14, 15)}
rng = np.random.default_rng(4)


def scan(a, b, minov=250):
    best = (-9, 0, 0, 0, 0)
    la, lb = len(a), len(b)
    for s in range(-(la - minov), lb - minov + 1):
        i0 = max(0, -s); i1 = min(la, lb - s)
        r = (a[i0:i1] - b[i0 + s:i1 + s]) % N
        f = np.bincount(r, minlength=N); m = len(r); e = m / N
        v = int(f.argmax()); z = (f[v] - e) / np.sqrt(e * 28 / 29)
        if z > best[0]:
            best = (float(z), s, v, int(f[v]), m)
    return best


for dom in ("runes", "differences"):
    real = []; null = []
    keys = list(secs)
    for x in range(len(keys)):
        for y in range(x + 1, len(keys)):
            a, b = secs[keys[x]], secs[keys[y]]
            if dom == "differences":
                a = (a[1:] - a[:-1]) % N; b = (b[1:] - b[:-1]) % N
            real.append(scan(a, b) + (keys[x], keys[y]))
            null.append(scan(a, rng.permutation(b))[0])
    real.sort(reverse=True)
    print(f"{dom}: largest z over all pairs and shifts: " + "; ".join(f"{z:.2f} (sec {p}/{q}, shift {s}, value {v}, {c}/{m})" for z, s, v, c, m, p, q in real[:4]))
    print(f"   shuffled: largest {max(null):.2f}, median of pair maxima {np.median(null):.2f} (real median {np.median([r[0] for r in real]):.2f}); a shared key over 1,000 runes would give about 5.3, over 250 runes 2.7 - only long overlaps are detectable")
    sys.stdout.flush()
