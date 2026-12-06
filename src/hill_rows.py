"""Hill cipher (matrix over GF(29)) with ANY key, block size 2..5.
Every plaintext rune of a Hill cipher is a fixed linear combination of the n cipher runes
of its block.  So for the right row (a_0..a_(n-1)) the values sum a_r * c_(block*n + r)
are English runes and have an index of coincidence of 1.75.  The rows can be searched one
at a time: all 29^n / 28 rows (scale does not matter), every block phase, every section
(blocks restart) and the whole text (blocks run through).  Covers a constant added to the
block as well.  A hit is far above 20; noise is about 5.
Usage: hill_rows.py n"""
import sys, os, time, itertools
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
from fingerprint import english_corpus
N = 29


def rows(n):
    """All coefficient vectors with first nonzero coefficient 1, at least two nonzero entries."""
    out = []
    for lead in range(n):
        rest = n - lead - 1
        if rest == 0:
            continue
        grid = np.array(list(itertools.product(range(N), repeat=rest)), dtype=np.int16)
        grid = grid[(grid != 0).any(1)]
        a = np.zeros((len(grid), n), dtype=np.int16)
        a[:, lead] = 1; a[:, lead + 1:] = grid
        out.append(a)
    R = np.concatenate(out)
    # a_r = 1, a_(r+1) = -1, rest 0 is the difference of neighbouring runes: its histogram has the
    # known hole at zero (missing doubles), which is not a Hill signal - leave these rows out
    nz = (R != 0).sum(1)
    isdiff = np.zeros(len(R), dtype=bool)
    for r in range(n - 1):
        isdiff |= (nz == 2) & (R[:, r] == 1) & (R[:, r + 1] == N - 1)
    return R[~isdiff]


def best_row(blocks, R, chunk=6000):
    """blocks: (B, n) cipher runes. Returns (z, row) of the most non-flat combination."""
    B = len(blocks)
    pairs = B * (B - 1) / 2; sd = np.sqrt(pairs * 28 / 841)
    best = (-9.0, None)
    bt = blocks.T.astype(np.int32)
    for a in range(0, len(R), chunk):
        r = R[a:a + chunk].astype(np.int32)
        v = (r @ bt) % N                                   # (rows, B)
        h = np.bincount((v + (np.arange(len(r)) * N)[:, None]).ravel(), minlength=len(r) * N).reshape(len(r), N).astype(np.float64)
        z = (((h * h).sum(1) - B) / 2 - pairs / N) / sd
        i = int(z.argmax())
        if z[i] > best[0]:
            best = (float(z[i]), r[i].tolist())
    return best


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    t0 = time.time()
    R = rows(n)
    print(f"block size {n}: {len(R)} rows"); sys.stdout.flush()
    rng = np.random.default_rng(6)
    # control: English under a random invertible matrix, 1,145 runes
    eng = np.array(english_corpus(20000)[5000:5000 + (1145 // n) * n]).reshape(-1, n)
    while True:
        Mx = rng.integers(0, N, (n, n))
        if round(np.linalg.det(Mx)) % N != 0:
            break
    ct = (eng @ Mx.T) % N
    z, row = best_row(ct, R)
    print(f"control (English, random {n}x{n} matrix, {len(ct) * n} runes): z = {z:.1f}, row {row}"); sys.stdout.flush()
    secs = {k: np.array(lp.idx(S[k])) for k in (7, 8, 9, 11, 12, 13, 14, 15)}
    whole = np.concatenate([np.array(lp.idx(S[k])) for k in range(7, 16)])
    whole2 = np.concatenate([secs[k] for k in secs])
    wins = [("whole text 7-15", whole), ("whole text without sec 10", whole2)] + [(f"sec {k}", c) for k, c in secs.items()]
    zr = best_row(rng.integers(0, N, (len(whole) // n, n)), R)
    print(f"noise (random runes, whole-text size): z = {zr[0]:.1f}"); sys.stdout.flush()
    for name, c in wins:
        res = []
        for ph in range(n):
            m = (len(c) - ph) // n
            if m < 60:
                continue
            z, row = best_row(c[ph:ph + m * n].reshape(m, n), R)
            res.append((z, ph, row))
        res.sort(reverse=True)
        print(f"{name}: best z = {res[0][0]:.2f} (phase {res[0][1]}, row {res[0][2]}); other phases: " + ", ".join(f"{z:.2f}" for z, _, _ in res[1:]) + f"  [{time.time() - t0:.0f}s]")
        sys.stdout.flush()
