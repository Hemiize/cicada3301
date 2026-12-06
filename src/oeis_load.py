"""Parse the downloaded OEIS 'stripped' file (untrusted data, only parsed as integers) into a
cache of key matrices mod 29:
  K0  a_n mod 29            Kphi  phi(a_n) mod 29 (1 <= a_n <= LIM)
  Kp  prime(a_n) mod 29 (1 <= a_n <= number of primes below LIM)
Rows: every sequence with at least MINT terms; first LMAX terms kept, -1 = no value.
A term without a phi/prime value ends that transform's key (shorter usable length).
Writes ../oeis_cache.npz.  Usage: oeis_load.py"""
import sys, os, gzip, time
import numpy as np
from numba import njit
sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SRC = os.path.join(ROOT, "downloads", "oeis_stripped", "stripped.gz")
NAMES = os.path.join(ROOT, "downloads", "oeis_names", "names.gz")
OUT = os.path.join(ROOT, "oeis_cache.npz")
N = 29
MINT, LMAX, LIM = 24, 112, 20_000_000


@njit(cache=True)
def phi_sieve(n):
    phi = np.arange(n + 1).astype(np.int64)
    for i in range(2, n + 1):
        if phi[i] == i:
            for j in range(i, n + 1, i):
                phi[j] -= phi[j] // i
    return phi


def load_names():
    out = {}
    with gzip.open(NAMES, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("#"):
                continue
            a, _, nm = line.partition(" ")
            out[a] = nm.strip()
    return out


if __name__ == "__main__":
    t0 = time.time()
    phi = phi_sieve(LIM)
    isp = phi == np.arange(LIM + 1) - 1; isp[:2] = False
    primes = np.nonzero(isp)[0]
    phi29 = (phi % N).astype(np.int8); pr29 = (primes % N).astype(np.int8)
    print(f"sieve to {LIM:,}: {len(primes):,} primes  [{time.time() - t0:.0f}s]"); sys.stdout.flush()
    ids, nts, rows = [], [], []
    with gzip.open(SRC, "rt", encoding="latin-1") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            a, _, rest = line.partition(" ")
            t = [x for x in rest.strip().strip(",").split(",") if x]
            if len(t) < MINT:
                continue
            try:
                v = [int(x) for x in t[:LMAX]]
            except ValueError:
                continue
            ids.append(int(a[1:])); nts.append(len(t)); rows.append(v)
    S = len(rows)
    print(f"{S:,} sequences with >= {MINT} terms  [{time.time() - t0:.0f}s]"); sys.stdout.flush()
    K0 = np.full((S, LMAX), -1, np.int8); Kphi = np.full((S, LMAX), -1, np.int8); Kp = np.full((S, LMAX), -1, np.int8)
    np_ = len(primes)
    for i, v in enumerate(rows):
        K0[i, :len(v)] = [x % N for x in v]
        for j, x in enumerate(v):
            if 1 <= x <= LIM:
                Kphi[i, j] = phi29[x]
            else:
                break
        for j, x in enumerate(v):
            if 1 <= x <= np_:
                Kp[i, j] = pr29[x - 1]
            else:
                break
    nm = load_names()
    names = np.array([nm.get(f"A{x:06d}", "")[:90] for x in ids])
    np.savez_compressed(OUT, ids=np.array(ids, np.int32), nterms=np.array(nts, np.int32), K0=K0, Kphi=Kphi, Kp=Kp, names=names)
    print(f"saved {OUT}: K0 / Kphi / Kp {K0.shape}; usable phi rows {(Kphi[:, MINT - 1] >= 0).sum():,}, prime rows {(Kp[:, MINT - 1] >= 0).sum():,}  [{time.time() - t0:.0f}s]")
