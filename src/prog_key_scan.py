"""Progressive periodic key: k_(i+L) = k_i + v (a keyword of length L that is shifted by v
after every pass; v = 0 is the plain Vigenere).  Then c_i - c_(i-jL) = p_i - p_(i-jL) + j*v,
so the value j*v is taken about 6.5 % of the time instead of 3.4 %, at every multiple jL.
G(L, v) = number of positions, pooled over j = 1, 2, ..., with c_i - c_(i-jL) = j*v;
z from the binomial.  Scan of every section, every L and v, and the same for random texts
with the real section lengths and the real doubles suppression.
Usage: prog_key_scan.py [seed nsim]"""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
N = 29
real = {k: np.array(lp.idx(S[k])) for k in (7, 8, 9, 11, 12, 13, 14, 15)}
VV = np.arange(N)


def scan(c, minpairs=150):
    """Return array of (z, L, v, count, pairs) rows for all L with enough pairs, best v per L."""
    n = len(c)
    out = []
    for L in range(2, n - 100):
        G = np.zeros(N); pairs = 0
        j = 1
        while j * L <= n - 30:
            r = (c[j * L:] - c[:-j * L]) % N
            h = np.bincount(r, minlength=N)
            G += h[(j * VV) % N]
            pairs += len(r)
            j += 1
        if pairs < minpairs:
            continue
        e = pairs / N
        z = (G - e) / np.sqrt(e * 28 / 29)
        v = int(z.argmax())
        out.append((float(z[v]), L, v, int(G[v]), pairs, j - 1))
    return out


def fake(n, rng):
    c = rng.integers(0, N, n)
    for i in range(1, n):
        if c[i] == c[i - 1] and rng.random() < 0.81:
            c[i] = (c[i] + rng.integers(1, N)) % N
    return c


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    nsim = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    rng = np.random.default_rng(1000 + seed)
    if seed == 0:
        # control: English under a progressive key of period 241, progression 3, section-8 length
        from fingerprint import english_corpus
        eng = np.array(english_corpus(15000)[2000:2000 + 1145])
        kw = rng.integers(0, N, 241)
        i = np.arange(1145)
        cc = (eng + kw[i % 241] + 3 * (i // 241)) % N
        r = sorted(scan(cc), reverse=True)[:3]
        print("control (1,145 runes, period 241, progression 3):", [(round(z, 2), L, v, g, p) for z, L, v, g, p, _ in r])
        allmax = -9
        for k, c in real.items():
            r = sorted(scan(c), reverse=True)
            print(f"sec {k}: " + "; ".join(f"z={z:.2f} L={L} v={v} {g}/{p} ({j} multiples)" for z, L, v, g, p, j in r[:5]))
            allmax = max(allmax, r[0][0])
        print(f"real text: largest z = {allmax:.2f}"); sys.stdout.flush()
    for s in range(nsim):
        mx = []
        for k, c in real.items():
            r = scan(fake(len(c), rng))
            mx.append(max(r)[0])
        print(f"sim {s}: largest z = {max(mx):.2f}; per section " + " ".join(f"{x:.2f}" for x in mx)); sys.stdout.flush()
