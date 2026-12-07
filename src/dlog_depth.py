"""Depth tests in the two step domains of the EA lead (segment_depth.py covered runes and steps mod 29 only).
If two stretches share a key in the multiplicative chain, step_a = n(p_a) k and step_b = n(p_b) k, then
step_a - step_b is flat but the RATIO is not: dlog step_a - dlog step_b = dlog n(p_a) - dlog n(p_b) (mod 28).
Same for the additive 28-step chain: (step_a - 1) - (step_b - 1) = p_a - p_b (mod 28).
  1. the 13 titled segments against each other, aligned at their starts, shifts -6..+6
  2. every lag 1..6000 inside the whole unread text and inside each section (key period or reuse anywhere)
IoC x 28 of the difference and of the sum; z from the number of pairs."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from solved import S
from fingerprint import prose_corpus
N = 29; M = 28
rng = np.random.default_rng(11)
DLOG = np.zeros(N, dtype=np.int64); v = 1
for e in range(28):
    DLOG[v] = e; v = v * 2 % N
SEGS = [(7, 0, 729), (8, 0, 119), (8, 119, 693), (8, 812, 333), (9, 0, 1729), (11, 0, 1894), (12, 0, 1021), (13, 0, 1433), (13, 1433, 91), (14, 0, 1468), (14, 1468, 121), (15, 0, 3008), (15, 3008, 308)]


def doms(r):
    """r: rune array -> (dlog step, step - 1), -1 where the step is 0; element j belongs to rune j + 1"""
    st = (r[1:] - r[:-1]) % N
    return np.where(st > 0, DLOG[st], -1), np.where(st > 0, st - 1, -1)


def ioc(a, b, sign):
    m = (a >= 0) & (b >= 0); n = int(m.sum())
    if n < 40:
        return 0.0, 0, 1.0
    h = np.bincount((a[m] + sign * b[m]) % M, minlength=M).astype(float)
    k = (h * (h - 1)).sum() / (n * (n - 1)) * M
    return (k - 1) / np.sqrt(2 * (M - 1)) * n, n, k


def hist(a, b, sign):
    m = (a >= 0) & (b >= 0)
    return np.bincount((a[m] + sign * b[m]) % M, minlength=M).astype(float)


def kz(h):
    n = h.sum(); k = (h * (h - 1)).sum() / (n * (n - 1)) * M
    return k, (k - 1) / np.sqrt(2 * (M - 1)) * n, int(n)


if __name__ == "__main__":
    secs = {k: np.array(lp.idx(S[k]), dtype=np.int64) for k in range(7, 16)}
    segs = [(f"{k}@{a}", secs[k][a:a + n]) for k, a, n in SEGS]
    for di, dname in enumerate(("dlog of step (ratio of steps)", "step - 1 mod 28")):
        print(f"--- {dname}")
        D = [(nm, doms(r)[di]) for nm, r in segs]
        line = []
        for sh in range(-6, 7):
            hm = np.zeros(M); hp = np.zeros(M)
            for i in range(len(D)):
                for j in range(i + 1, len(D)):
                    a = D[i][1]; b = D[j][1]
                    if sh >= 0:
                        a = a[sh:]
                    else:
                        b = b[-sh:]
                    n = min(len(a), len(b))
                    if n < 20:
                        continue
                    hm += hist(a[:n], b[:n], -1); hp += hist(a[:n], b[:n], 1)
            km, zm, n = kz(hm); kp, zp, _ = kz(hp)
            line.append(f"{sh:+d}: {km:.3f}/{kp:.3f}")
            if sh == 0:
                n0 = n
        print("  1. segments aligned at their starts, all 78 pairs pooled, by shift (A - B / A + B): " + "  ".join(line) + f"   ({n0} pairs at shift 0)")
        single = []
        for i in range(len(D)):
            for j in range(i + 1, len(D)):
                n = min(len(D[i][1]), len(D[j][1]))
                for sign, nm in ((-1, "A - B"), (1, "A + B")):
                    z, m, k = ioc(D[i][1][:n], D[j][1][:n], sign)
                    if m:
                        single.append((z, f"{D[i][0]} / {D[j][0]} {nm}: {k:.3f} on {m}"))
        single.sort(reverse=True)
        print(f"     single pairs at shift 0 ({len(single)} tests): largest " + "; ".join(f"{b} (z {a:+.1f})" for a, b in single[:4]))
        # 2. every lag
        whole = np.concatenate([np.concatenate([doms(secs[k])[di], [-1]]) for k in range(7, 16)])
        for nm, y, lmax in [("whole unread text", whole, 6000)] + [(f"section {k}", doms(secs[k])[di], min(len(secs[k]) // 2, 1600)) for k in range(7, 16) if len(secs[k]) > 200]:
            res = []
            for L in range(1, lmax + 1):
                for sign, sn in ((-1, "-"), (1, "+")):
                    z, m, k = ioc(y[:-L], y[L:], sign)
                    if m:
                        res.append((z, L, sn, k, m))
            zs = np.array([r[0] for r in res]); res.sort(reverse=True)
            print(f"  2. {nm}: {len(res)} lag tests, mean z {zs.mean():+.2f}, sd {zs.std():.2f}; largest: " + "; ".join(f"lag {L} y_i {sn} y_(i+L): {k:.3f} on {m} (z {z:+.1f})" for z, L, sn, k, m in res[:3]))
    # controls: two English texts through the multiplicative chain with one random key
    eng = np.array(prose_corpus("runes", "train"), dtype=np.int64)
    for n in (120, 300, 700):
        zs = []
        for trial in range(30):
            key = rng.integers(1, N, n)
            out = []
            for a0 in rng.integers(0, len(eng) - n, 2):
                num = (eng[a0:a0 + n] + 1) % N; c = [int(rng.integers(0, N))]
                for i in range(n):
                    c.append((c[-1] + num[i] * key[i]) % N)
                out.append(doms(np.array(c))[0])
            zs.append(ioc(out[0], out[1], -1)[0])
        print(f"control, two English texts, multiplicative chain, same key, {n} runes: z of the ratio test {np.mean(zs):+.1f} (30 trials, min {np.min(zs):+.1f})")
    # control: period-1000 key inside one text
    n = 3000; key = np.tile(rng.integers(1, N, 1000), 3); a0 = 5000; num = (eng[a0:a0 + n] + 1) % N; c = [3]
    for i in range(n):
        c.append((c[-1] + num[i] * key[i]) % N)
    y = doms(np.array(c))[0]; z, m, k = ioc(y[:-1000], y[1000:], -1)
    print(f"control, key of period 1000 in 3,000 runes: lag 1000 gives {k:.3f} (z {z:+.1f})")
