"""Same generators as modgen_attack, but the key value is the top base-29 digit floor(29 x / m)
(for the multiplicative family with g = 29 this is the base-29 expansion of x0 / P).
Every starting state is tried, so any key offset is covered.
 1. multiplicative: x_n = x0 * g^n mod P                    (all g, all x0)
 2. polynomial:     x_n = (n0 + n)^e mod P                  (all e, all n0)
 3. power map:      x_(n+1) = x_n^e mod M, M = 3301 * 1033  (all x0; e = 2, 3, 5, 7, 17, 65537)
 4. Fibonacci:      x_(n+1) = x_n + x_(n-1) mod P           (all x0, x1)
Scored on the first 60 runes of every unsolved section (two 30-rune halves, the
second may slip 0-2 key positions), sign + and -. English is about -151 +- 12."""
import sys, os, time
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from prng_attack import score_block, STARTS, K, N
from fingerprint import english_corpus

ENG = np.array(english_corpus(2000)[700:760])


def primitive_root(P):
    fs, m, d = [], P - 1, 2
    while d * d <= m:
        if m % d == 0:
            fs.append(d)
            while m % d == 0:
                m //= d
        d += 1
    if m > 1:
        fs.append(m)
    for g in range(2, P):
        if all(pow(g, (P - 1) // f, P) != 1 for f in fs):
            return g


class Best:
    def __init__(self, name):
        self.name, self.best, self.n, self.t = name, (-1e9, ""), 0, time.time()

    def feed(self, Kmat, describe):
        for a in range(0, len(Kmat), 200000):
            b, info = score_block(Kmat[a:a + 200000].astype(np.int64))
            self.n += len(b)
            i = int(b.argmax())
            if b[i] > self.best[0]:
                self.best = (float(b[i]), describe(a + i) + f" section {STARTS[info[i] // 2][0]} sign {'+-'[info[i] % 2]}")

    def report(self, selftest):
        print(f"{self.name}: {self.n} candidates, best {self.best[0]:.0f} at {self.best[1]}; self-test {selftest:.0f}  [{time.time()-self.t:.0f}s]")
        sys.stdout.flush()


def selftest(keyrow):
    """Encrypt English with this key row, put it in as a fake section, score the row."""
    saved = STARTS[0]
    STARTS[0] = (99, (ENG + keyrow[:60]) % N)
    b, _ = score_block(keyrow[None, :].astype(np.int64))
    STARTS[0] = saved
    return float(b[0])


OUT = lambda x, m: x * 29 // m  # top base-29 digit of x/m
n64 = np.arange(K, dtype=np.int64)


def fam_mult(P):
    g0 = primitive_root(P)
    pw = np.ones(P - 1, dtype=np.int64)
    for t in range(1, P - 1):
        pw[t] = pw[t - 1] * g0 % P
    pw29 = OUT(pw, P).astype(np.int8)
    B = Best(f"multiplicative mod {P}")
    b = np.arange(P - 1, dtype=np.int64)[:, None]
    st = None
    for a in range(1, P - 1):
        Kmat = pw29[(b + a * n64[None, :]) % (P - 1)]
        if st is None and a == min(5, P - 3):
            st = selftest(Kmat[123 % len(Kmat)])
        B.feed(Kmat, lambda i, a=a: f"g={pow(g0, a, P)} x0={pw[i]}")
    B.report(st)


def fam_poly(P):
    g0 = primitive_root(P)
    lg = np.zeros(P, dtype=np.int64); x = 1
    pw = np.ones(P - 1, dtype=np.int64)
    for t in range(P - 1):
        pw[t] = x; lg[x] = t; x = x * g0 % P
    B = Best(f"polynomial n^e mod {P}")
    idx = (np.arange(P, dtype=np.int64)[:, None] + n64[None, :]) % P
    st = None
    for e in range(1, P - 1):
        v = pw[(e * lg) % (P - 1)]; v[0] = 0
        Kmat = OUT(v, P).astype(np.int8)[idx]
        if e == 3:
            st = selftest(Kmat[321 % len(Kmat)])
        B.feed(Kmat, lambda i, e=e: f"e={e} n0={i}")
    B.report(st)


def fam_power(M, exps):
    for e in exps:
        B = Best(f"power map x^{e} mod {M}")
        st = None
        for a in range(0, M, 400000):
            x = np.arange(a, min(M, a + 400000), dtype=object if M > 3_000_000_000 else np.int64)
            Kmat = np.empty((len(x), K), dtype=np.int8)
            for j in range(K):
                Kmat[:, j] = OUT(x, M)
                y = np.ones_like(x); base = x.copy(); ee = e
                while ee:
                    if ee & 1:
                        y = y * base % M
                    base = base * base % M
                    ee >>= 1
                x = y
            if st is None:
                st = selftest(Kmat[3301])
            B.feed(Kmat, lambda i, a=a: f"x0={a + i}")
        B.report(st)


def fam_fib(P):
    B = Best(f"Fibonacci mod {P}")
    st = None
    for x0 in range(P):
        a = np.full(P, x0, dtype=np.int64); b = np.arange(P, dtype=np.int64)
        Kmat = np.empty((P, K), dtype=np.int8)
        for j in range(K):
            Kmat[:, j] = OUT(a, P)
            a, b = b, (a + b) % P
        if x0 == 3:
            st = selftest(Kmat[1000 % P])
        B.feed(Kmat, lambda i, x0=x0: f"x0={x0} x1={i}")
    B.report(st)


if __name__ == "__main__":
    for P in [p for p in range(67, 1100) if all(p % d for d in range(2, int(p ** .5) + 1))]:
        fam_mult(P); fam_poly(P); fam_fib(P)
    fam_power(3301 * 1033, (2, 3, 5, 7, 17, 65537))
    for P in (3301, 3299, 3307):
        fam_mult(P); fam_poly(P); fam_fib(P)
    print("English 60-rune text scores about -151 +- 12; anything above about -170 would be a hit.")
