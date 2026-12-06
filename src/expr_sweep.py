"""Enumerated integer sequences as key streams, tested without assuming any alphabet.
Sequences: f(g(b(n))) for unary number-theoretic functions f, g and index sequences b,
and h1(n) + h2(n), h1(n) - h2(n), h1(n) * h2(n) for all pairs of the one-level sequences.
Test: positions with the same key value mod 29 share one substitution alphabet, so the
cipher runes inside a class coincide more often (V1), likewise for cipher differences
(V3: cipher-autokey plus stream).  z = (coincidences - pairs * kappa) / sqrt(pairs * kappa * (1 - kappa)), kappa = chance of a
coincidence computed from the window's own histogram.
Windows: the whole unsolved text (key running through) and every section (key restart),
key offset 0..300.  The key must stay aligned over the window.
Usage: expr_sweep.py part parts      (splits the pair list for parallel runs)"""
import sys, os, time, itertools
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as win
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S

N = 29
LIM = int(os.environ.get("EXPR_LIM", 2_500_000))
NOFF = 301
secs = {k: np.array(lp.idx(S[k]), dtype=np.int64) for k in range(7, 16)}
WHOLE = np.concatenate([secs[k] for k in range(7, 16)])
MLEN = len(WHOLE) + int(os.environ.get("EXPR_NOFF", NOFF)) + 5


def tables():
    sieve = np.ones(LIM, dtype=bool); sieve[:2] = False
    for i in range(2, int(LIM ** 0.5) + 1):
        if sieve[i]:
            sieve[i * i::i] = False
    primes = np.nonzero(sieve)[0].astype(np.int64)
    phi = np.arange(LIM, dtype=np.int64)
    rad = np.ones(LIM, dtype=np.int64)
    gpf = np.ones(LIM, dtype=np.int64)
    lpf = np.zeros(LIM, dtype=np.int64)
    bigom = np.zeros(LIM, dtype=np.int64)
    sopfr = np.zeros(LIM, dtype=np.int64)
    sigma = np.ones(LIM, dtype=np.int64)
    tau = np.ones(LIM, dtype=np.int64)
    for p in primes:
        p = int(p)
        phi[p::p] -= phi[p::p] // p
        rad[p::p] *= p
        gpf[p::p] = p
        pk, e = p, 1
        # sigma and tau are multiplicative: handle exact prime powers
        mult_s = np.ones(0)
        while pk < LIM:
            bigom[pk::pk] += 1; sopfr[pk::pk] += p
            pk *= p; e += 1
    for p in primes[::-1]:
        lpf[int(p)::int(p)] = p
    # sigma, tau through the exponent of each prime (vectorised per prime for small primes, direct for large)
    expo = np.zeros(LIM, dtype=np.int64)
    for p in primes:
        p = int(p)
        if p * p >= LIM:
            sigma[p::p] *= (p + 1); tau[p::p] *= 2
            continue
        expo[:] = 0
        pk = p
        while pk < LIM:
            expo[pk::pk] += 1; pk *= p
        idx = np.nonzero(expo)[0]
        e = expo[idx]
        sigma[idx] *= (p ** (e + 1) - 1) // (p - 1)
        tau[idx] *= (e + 1)
    pix = np.cumsum(sieve).astype(np.int64)
    return dict(sieve=sieve, primes=primes, phi=phi, rad=rad, gpf=gpf, lpf=lpf, bigom=bigom, sopfr=sopfr, sigma=sigma, tau=tau, pix=pix)


T = tables()
PR = T["primes"]


def tab(name):
    t = T[name]
    def f(x):
        ok = (x >= 1) & (x < LIM)
        return np.where(ok, t[np.clip(x, 0, LIM - 1)], -1), ok
    return f


def prime_of(x):       # x-th prime, 1-based
    ok = (x >= 1) & (x <= len(PR))
    return np.where(ok, PR[np.clip(x - 1, 0, len(PR) - 1)], -1), ok


def next_prime(x):
    i = np.searchsorted(PR, x, side="right")
    ok = (x >= 0) & (i < len(PR))
    return np.where(ok, PR[np.clip(i, 0, len(PR) - 1)], -1), ok


def prev_prime(x):
    i = np.searchsorted(PR, x, side="left") - 1
    ok = (i >= 0) & (x < LIM)
    return np.where(ok, PR[np.clip(i, 0, len(PR) - 1)], -1), ok


def digsum(x):
    y = x.copy(); s = np.zeros_like(x)
    while (y > 0).any():
        s += y % 10; y //= 10
    return s, x >= 0


def digrev(x):
    y = x.copy(); r = np.zeros_like(x)
    while (y > 0).any():
        m = y > 0
        r = np.where(m, r * 10 + y % 10, r); y //= 10
    return r, x >= 0


def simple(fn):
    return lambda x: (fn(x), np.ones(len(x), dtype=bool))


U = {
    "phi": tab("phi"), "sigma": tab("sigma"), "tau": tab("tau"), "rad": tab("rad"), "gpf": tab("gpf"), "lpf": tab("lpf"),
    "Omega": tab("bigom"), "sopfr": tab("sopfr"), "pi": tab("pix"), "prime": prime_of, "nextprime": next_prime, "prevprime": prev_prime,
    "digsum": digsum, "digrev": digrev, "x-1": simple(lambda x: x - 1), "x+1": simple(lambda x: x + 1), "2x+1": simple(lambda x: 2 * x + 1),
    "x^2": simple(lambda x: x * x), "x(x+1)/2": simple(lambda x: x * (x + 1) // 2), "x div 2": simple(lambda x: x // 2),
}
nn = np.arange(1, MLEN + 1, dtype=np.int64)
comp = np.nonzero(~T["sieve"][4:])[0][:MLEN] + 4
semi = np.nonzero(T["bigom"][:120000] == 2)[0][:MLEN]
sqf = np.nonzero((T["rad"][:60000] == np.arange(60000)) & (np.arange(60000) > 0))[0][:MLEN]
fib = np.zeros(MLEN, dtype=object); a, b = 1, 1
for i in range(MLEN):
    fib[i] = a; a, b = b, a + b
BASE = {"n": nn, "p_n": PR[:MLEN], "composite_n": comp, "semiprime_n": semi, "squarefree_n": sqf}


def apply(fname, x):
    v, ok = U[fname](x)
    return v, ok


def gen_level1():
    out = {}
    for bn, b in BASE.items():
        out[bn] = b
        for g in U:
            v, ok = apply(g, b)
            if ok.all():
                out[f"{g}({bn})"] = v
    return out


def gen_level2(l1):
    out = {}
    for name, x in l1.items():
        if "(" not in name:
            continue
        for f in U:
            v, ok = apply(f, x)
            if ok.all():
                out[f"{f}({name})"] = v
    return out


def stat_all(sym, ncell, s, noff):
    n = len(sym)
    W = win(s, n)[:noff]
    blk = W + sym[None, :] + (np.arange(len(W), dtype=np.int64) * ncell)[:, None]
    h = np.bincount(blk.ravel(), minlength=len(W) * ncell).reshape(len(W), ncell).astype(np.float64)
    return (h * h).sum(1)


WINDOWS = [("whole", WHOLE)] + [(f"sec {k}", secs[k]) for k in (7, 8, 9, 11, 12, 13, 14, 15)]
PRE = []
for wname, c in WINDOWS:
    d = (c[1:] - c[:-1]) % N
    kap = []
    for arr in (c, d):
        f = np.bincount(arr, minlength=N).astype(np.float64); m = len(arr)
        kap.append(float((f * (f - 1)).sum() / (m * (m - 1))))     # chance of a coincidence in this window
    PRE.append((wname, c * N, d * N, kap[0], kap[1]))
ZERO = {len(c): np.zeros(len(c), dtype=np.int64) for _, c in WINDOWS}
ZERO.update({len(c) - 1: np.zeros(len(c) - 1, dtype=np.int64) for _, c in WINDOWS})


def test(s29):
    """Return list of (z, window, variant, offset)."""
    res = []
    for wname, s1, s3, k1, k3 in PRE:
        for v, sym, kap in (("V1", s1, k1), ("V3", s3, k3)):
            n = len(sym)
            sv = s29 if v == "V1" else s29[1:]
            if len(sv) < n + NOFF:
                continue
            cls = stat_all(ZERO[n], N, sv, NOFF)
            pairs = (cls - n) / 2
            co = (stat_all(sym, N * N, sv, NOFF) - n) / 2
            z = (co - pairs * kap) / np.sqrt(pairs * kap * (1 - kap))
            o = int(z.argmax())
            res.append((float(z[o]), wname, v, o))
    return res


if __name__ == "__main__":
    part = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    parts = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    t0 = time.time()
    l1 = gen_level1()
    l2 = gen_level2(l1)
    print(f"{len(l1)} one-level and {len(l2)} two-level sequences  [{time.time() - t0:.0f}s]"); sys.stdout.flush()
    # control: English under 29 unrelated alphabets, key phi(p_n) from offset 77
    from fingerprint import english_corpus
    rng = np.random.default_rng(17)
    A = [rng.permutation(N) for _ in range(N)]
    key = (l1["phi(p_n)"] % N)
    eng = np.array(english_corpus(15000)[1000:1000 + len(secs[7])])
    saved = PRE[1]
    cc = np.array([A[int(k)][int(p)] for p, k in zip(eng, key[77:])])
    PRE[1] = ("control", cc * N, ((cc[1:] - cc[:-1]) % N) * N, 1 / N, 1 / N)
    r = [x for x in test(key) if x[1] == "control"]
    print("control (729 runes, 29 unrelated alphabets, phi(p_n) from offset 77):", r)
    PRE[1] = saved
    best = []
    count = 0

    def feed(name, raw):
        global count
        s29 = np.asarray(raw % N).astype(np.int64)
        f = np.bincount(s29[:13000], minlength=N)
        if f.max() > 0.5 * 13000:        # nearly constant: no information
            return
        count += 1
        for z, w, v, o in test(s29):
            best.append((z, name, w, v, o))
        if len(best) > 4000:
            best.sort(reverse=True); del best[400:]

    singles = dict(l1); singles.update(l2)
    names = list(singles)
    if part == 0:
        for nm in names:
            feed(nm, singles[nm])
        feed("Fibonacci F_n", fib)
        for nm in list(l1):
            feed(f"F_n + {nm}", fib + l1[nm].astype(object)); feed(f"F_n * {nm}", fib * l1[nm].astype(object))
        print(f"singles done: {count} streams  [{time.time() - t0:.0f}s]"); sys.stdout.flush()
    pairs = list(itertools.combinations(list(l1), 2))
    for j, (a, b) in enumerate(pairs):
        if j % parts != part:
            continue
        x, y = l1[a] % N, l1[b] % N
        feed(f"{a} + {b}", x + y); feed(f"{a} - {b}", x - y); feed(f"{a} * {b}", x * y)
        if j % (parts * 200) == part:
            best.sort(reverse=True)
            print(f"  pair {j}/{len(pairs)}: {count} streams, best z {best[0][0]:.2f} {best[0][1:]}  [{time.time() - t0:.0f}s]"); sys.stdout.flush()
    best.sort(reverse=True)
    print(f"\n{count} streams tested. Largest z (noise maximum about 5.5; a hit is 12 or more on a section, far more on the whole text):")
    for z, name, w, v, o in best[:15]:
        print(f"  z = {z:5.2f}  {name}  window {w}  {v}  offset {o}")
