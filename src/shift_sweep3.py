"""Shift-invariant sweep, third stream set:
 - primes taken with a stride: p_(a*n + b) for a = 2..40, every b (offset up to 2,000 steps)
 - further number-theoretic streams at every offset 0..20,000: partition numbers,
   Bell numbers, Carmichael lambda(n), rad(n), sigma_2(n), n*phi(n), 2^n mod p_n,
   n! mod p_n, p_n^2 mod p_(n+1), Collatz stopping times, lucky numbers, Ulam numbers,
   cumulative gematria (prime-value) sums of the solved Liber Primus plaintext.
plaintext = (+-c +- stream + t) mod 29 for all 29 shifts t, both directions."""
import sys, os
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as win
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
import shift_sweep as ss
from shift_sweep import LT, N, L, PRall, phi

M = 20200


def partitions(n):
    p = np.zeros(n + 1, dtype=np.int64); p[0] = 1
    pent = []
    k = 1
    while k * (3 * k - 1) // 2 <= n:
        pent.append((k * (3 * k - 1) // 2, 1 if k % 2 else -1))
        pent.append((k * (3 * k + 1) // 2, 1 if k % 2 else -1))
        k += 1
    for i in range(1, n + 1):
        s = 0
        for g, sg in pent:
            if g > i:
                break
            s += sg * p[i - g]
        p[i] = s % N
    return p


def bell(n):
    out = np.zeros(n, dtype=np.int64)
    row = np.array([1], dtype=np.int64)
    for i in range(n):
        out[i] = row[0]
        new = np.empty(len(row) + 1, dtype=np.int64)
        new[0] = row[-1]
        new[1:] = (row[-1] + np.cumsum(row)) % N
        row = new
    return out


def carmichael(n):
    from math import gcd
    lam = np.ones(n + 1, dtype=np.int64)
    spf = np.zeros(n + 1, dtype=np.int64)
    for p in PRall[PRall <= n][::-1]:
        spf[p::p] = p
    rad = np.ones(n + 1, dtype=np.int64)
    for m in range(2, n + 1):
        x, l, r = m, 1, 1
        while x > 1:
            p = int(spf[x]); e = 0
            while x % p == 0:
                x //= p; e += 1
            lp_ = (p - 1) * p ** (e - 1) if (p > 2 or e < 3) else 2 ** (e - 2)
            l = l * lp_ // gcd(l, lp_); r *= p
        lam[m] = l; rad[m] = r
    return lam, rad


def collatz(n):
    out = np.zeros(n + 1, dtype=np.int64)
    for m in range(2, n + 1):
        x, s = m, 0
        while x >= m:
            x = x // 2 if x % 2 == 0 else 3 * x + 1; s += 1
            if x < m:
                break
        out[m] = s + out[x] if x < m else s
    return out


def lucky(n):
    a = list(range(1, n, 2)); i = 1
    while i < len(a) and a[i] <= len(a):
        del a[a[i] - 1::a[i]]; i += 1
    return np.array(a, dtype=np.int64)


def ulam(count):
    u = [1, 2]; sums = {3: 1}
    cand = 3
    while len(u) < count:
        if sums.get(cand, 0) == 1:
            for x in u:
                sums[x + cand] = sums.get(x + cand, 0) + 1
            u.append(cand)
        cand += 1
    return np.array(u, dtype=np.int64)


def build():
    st = {}
    nn = np.arange(1, M + 1, dtype=np.int64)
    PR = PRall[:M]
    st["partitions p(n)"] = partitions(M)
    st["Bell numbers"] = bell(6000)
    lam, rad = carmichael(M)
    st["Carmichael lambda(n)"] = lam[1:]; st["rad(n)"] = rad[1:]
    s2 = np.zeros(M + 1, dtype=np.int64)
    for d in range(1, M + 1):
        s2[d::d] += d * d
    st["sigma_2(n)"] = s2[1:]
    st["n*phi(n)"] = nn * phi[1:M + 1]
    st["2^n mod p_n"] = np.array([pow(2, int(n), int(p)) for n, p in zip(nn, PR)], dtype=np.int64)
    f, x = [], 1
    fac = np.zeros(M, dtype=np.int64)
    for i in range(M):
        fac[i] = 1
    # n! mod p_n computed directly for n up to 3000 (longer is slow)
    vals = []
    for i in range(3000):
        p = int(PR[i]); x = 1
        for j in range(2, i + 2):
            x = x * j % p
        vals.append(x)
    st["n! mod p_n"] = np.array(vals, dtype=np.int64)
    st["p_n^2 mod p_(n+1)"] = (PR * PR) % PRall[1:M + 1]
    st["Collatz steps"] = collatz(M)[1:]
    st["lucky numbers"] = lucky(260000)[:M]
    st["Ulam numbers"] = ulam(4000)
    # cumulative gematria sums of the solved plaintext
    try:
        from attacks import solved_plain_runes
        pl = np.array(solved_plain_runes(), dtype=np.int64)
        pv = np.array(lp.PRIME)[pl]
        st["cumsum gematria of solved text"] = np.cumsum(pv)
        st["cumsum index of solved text"] = np.cumsum(pl)
    except Exception as ex:
        print("solved-text streams unavailable:", ex)
    out = {k: (np.asarray(v) % N).astype(np.int64) for k, v in st.items() if len(v) >= L + 5}
    stride = {}
    for a in range(2, 41):
        for b in range(a):
            stride[f"p_({a}n+{b})"] = (PRall[b::a][:2000 + L] % N).astype(np.int64)
    return out, stride


if __name__ == "__main__":
    funcs, stride = build()
    print("function streams:", ", ".join(f"{k}({len(v)})" for k, v in funcs.items()))
    print(len(stride), "stride streams of", len(next(iter(stride.values()))), "values"); sys.stdout.flush()
    ae = np.array(lp.idx(S[16].split('%')[1])[:L])
    from fingerprint import english_corpus
    eng = np.array(english_corpus(3000)[1000:1000 + L])
    for name, table, ctrl in (("functions", funcs, "partitions p(n)"), ("strides", stride, "p_(7n+3)")):
        ss.STREAMS = table
        k = table[ctrl][555:555 + L]
        sc, d = ss.sweep((5 - eng - k) % N)
        print(f"[{name}] control ({ctrl} at offset 555, negated, shift 5): {sc:.1f}  {d[:110]}"); sys.stdout.flush()
        for kk in range(7, 16):
            pgs = [pg for pg in S[kk].split('%') if len(lp.idx(pg)) >= L]
            for j, pg in enumerate(pgs[:2]):
                sc, d = ss.sweep(np.array(lp.idx(pg)[:L]))
                print(f"[{name}] sec {kk:2d} page#{j}: best {sc:7.1f}  {d[:115]}"); sys.stdout.flush()
