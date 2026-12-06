"""Mechanism track, follow-up 4: 'if the cipher rune repeats the previous one, retry with f(k)'.
With c = p + k (mod 29) and a would-be double, the retry c' = p + f(k) is again a double exactly
when f(k) = k (mod 29) (one retry) -> leak share = P(f(k) = k).  Computed exactly over the key
distribution: uniform 0..28, uniform 1..28, raw primes (first 100,000) and raw phi(p) = p-1.
Also checked by direct simulation for a few rules (c = p + k with random p)."""
import sys, os, math, random
sys.path.insert(0, os.path.dirname(__file__))
import lp

N = 29


def primes(n):
    s = bytearray([1]) * (n + 1); s[0] = s[1] = 0
    for i in range(2, int(n ** 0.5) + 1):
        if s[i]:
            s[i * i::i] = bytearray(len(s[i * i::i]))
    return [i for i in range(n + 1) if s[i]]


def phi(n):
    r, m, p = n, n, 2
    while p * p <= m:
        if m % p == 0:
            while m % p == 0:
                m //= p
            r -= r // p
        p += 1
    if m > 1:
        r -= r // m
    return r


def sigma(n):
    if n <= 0:
        return 0
    r, m, p = 1, n, 2
    while p * p <= m:
        if m % p == 0:
            t = 1; q = 1
            while m % p == 0:
                m //= p; q *= p; t += q
            r *= t
        p += 1
    if m > 1:
        r *= 1 + m
    return r


P = primes(1_300_000)[:100_000]
PR = {i: lp.PRIME[i] for i in range(29)}

RULES = {
    "k+1": lambda k: k + 1,
    "next key element (independent)": None,          # handled separately: leak 1/29
    "same k again (bug)": lambda k: k,
    "2k": lambda k: 2 * k,
    "-k": lambda k: -k,
    "28-k (atbash on key)": lambda k: 28 - k,
    "k^2": lambda k: k * k,
    "k^3": lambda k: k ** 3,
    "k^5": lambda k: k ** 5,
    "k^8": lambda k: k ** 8,
    "k^13": lambda k: k ** 13,
    "k^-1 (0->0)": lambda k: pow(k % 29, 27, 29),
    "phi(k) (raw k)": lambda k: phi(k) if k > 0 else 0,
    "gematria prime of k mod 29": lambda k: PR[k % 29],
    "gematria prime of k - 1": lambda k: PR[k % 29] - 1,
    "k + gematria prime of k": lambda k: k + PR[k % 29],
    "k*gematria prime of k": lambda k: k * PR[k % 29],
    "sigma(k)": lambda k: sigma(k),
    "k(k+1)/2 (triangular)": lambda k: k * (k + 1) // 2,
    "digit sum of k": lambda k: sum(map(int, str(k))),
    "k reversed (decimal)": lambda k: int(str(k)[::-1]),
}


def leak(f, keys):
    return sum(1 for k in keys if (f(k) - k) % N == 0) / len(keys)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    dists = {
        "uniform 0..28": list(range(29)),
        "uniform 1..28": list(range(1, 29)),
        "raw primes p_n": P,
        "raw p_n - 1": [p - 1 for p in P],
    }
    print("target: about 19 % of would-be doubles survive (86 of ~447)\n")
    print(f"{'rule':32s} " + " ".join(f"{d:>15s}" for d in dists))
    for name, f in RULES.items():
        if f is None:
            print(f"{name:32s} " + " ".join(f"{1/29:15.3f}" for _ in dists))
            continue
        row = []
        for d, keys in dists.items():
            try:
                row.append(f"{leak(f, keys):15.3f}")
            except Exception:
                row.append(f"{'-':>15s}")
        print(f"{name:32s} " + " ".join(row))
    print("\nall powers k^e, uniform key 0..28: leak = (1 + gcd(e-1, 28)) / 29")
    for e in range(2, 29):
        print(f"  e={e:2d} leak={leak(lambda k: pow(k, e, 29), range(29)):.3f}", end="\n" if e % 6 == 1 else "")
    print()
    # direct simulation check for k^5 and k^2: English-free (uniform p), single retry
    rng = random.Random(5)
    for name, f in (("k^5", lambda k: pow(k, 5, 29)), ("k^2", lambda k: k * k % 29), ("next key", None)):
        prev = 0; would = surv = 0
        for _ in range(400000):
            p = rng.randrange(29); k = rng.randrange(29)
            c = (p + k) % 29
            if c == prev:
                would += 1
                c = (p + (f(k) if f else rng.randrange(29))) % 29
                surv += c == prev
            prev = c
        print(f"simulation {name}: {surv}/{would} = {surv/would:.3f} of would-be doubles survive")


if __name__ == "__main__":
    main()
