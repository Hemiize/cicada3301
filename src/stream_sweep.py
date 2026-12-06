"""Sweep aperiodic, uniform-looking streams (base-29 expansions of constants, more
prime / divisor sequences) through the exact page-prefix search with F interrupter
and the repeat-skip rule (decode() from reject_attack)."""
import sys, os
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import word_spans, S
from attacks import totient

L = 5000
B = 29
PREC = 4200  # base-29 digits


def isqrt(n):
    x = int(n ** 0.5) if n < 1 << 60 else 1 << ((n.bit_length() + 1) // 2)
    while True:
        y = (x + n // x) // 2
        if y >= x:
            return x
        x = y


SCALE = B ** PREC


def digits29(v):
    """v = integer floor(x * 29^PREC) -> base-29 digits after the point (and integer part dropped)."""
    frac = v % SCALE
    out = []
    for _ in range(PREC - 10):
        frac *= B
        out.append(frac // SCALE); frac %= SCALE
    return out


def arctan_inv(x, one):
    s = t = one // x; x2 = x * x; k = 1; sign = 1
    while t:
        t //= x2; k += 2; sign = -sign
        s += sign * (t // k)
    return s


one = SCALE * B ** 20
pi = (16 * arctan_inv(5, one) - 4 * arctan_inv(239, one)) // B ** 20
e_v, t, k = 0, one, 1
while t:
    e_v += t; t //= k; k += 1
e_v //= B ** 20
ln2 = 0
k = 1
t = one
while True:  # ln2 = sum 1/(k 2^k)
    term = one // (k * (1 << k))
    if not term:
        break
    ln2 += term; k += 1
ln2 //= B ** 20
CONST = {
    "pi b29": pi, "e b29": e_v, "ln2 b29": ln2,
    "sqrt2 b29": isqrt(2 * SCALE * SCALE), "sqrt3 b29": isqrt(3 * SCALE * SCALE),
    "sqrt5 b29": isqrt(5 * SCALE * SCALE), "phi b29": (SCALE + isqrt(5 * SCALE * SCALE)) // 2,
    "1/3301 b29": SCALE // 3301, "1/1033 b29": SCALE // 1033, "sqrt3301 b29": isqrt(3301 * SCALE * SCALE),
}
STREAMS = {k: digits29(v) for k, v in CONST.items()}

PR = lp.primes(L + 50)
cum = [0]
for p in PR:
    cum.append(cum[-1] + p)
sigma = [sum(d for d in range(1, n + 1) if n % d == 0) if n < 3000 else 0 for n in range(1, 3000)]
STREAMS.update({
    "p^2": [p * p for p in PR], "p^3": [p ** 3 for p in PR], "p*n": [p * i for i, p in enumerate(PR)],
    "p+n": [p + i for i, p in enumerate(PR)], "p-n": [p - i for i, p in enumerate(PR)],
    "cumsum primes": cum[1:], "super-primes p_p": [PR[p - 1] for p in PR if p - 1 < len(PR)],
    "phi(p)*p": [(p - 1) * p for p in PR], "phi(n)^2": [totient(n) ** 2 for n in range(1, L)],
    "sigma(n)": sigma, "pi(n)": [sum(1 for p in PR if p <= n) for n in range(1, 3000)],
    "composites": [n for n in range(4, 8000) if any(n % d == 0 for d in range(2, int(n ** .5) + 1))],
    "phi(phi(p))": [totient(p - 1) for p in PR], "gematria of n-th prime digits": [int(ch) for p in PR for ch in str(p)],
    "primes mod 29 squared": [(p % 29) ** 2 for p in PR],
    "3301 + p": [3301 + p for p in PR], "p xor n": [p ^ i for i, p in enumerate(PR)],
})



if __name__ == "__main__":
    from reject_attack import decode, pages, LIMIT
    print("streams:", len(STREAMS), {k: len(v) for k, v in STREAMS.items()})
    for k, jpg, pg in pages:
        c = lp.idx(pg)[:LIMIT]
        spans = [(a, b) for a, b in word_spans(pg) if b <= len(c)]
        word_end = {b - 1: a for a, b in spans}
        tot = sum(b - a for a, b in spans)
        best = (0, "")
        for name, st in STREAMS.items():
            for off in range(0, 100):
                key = st[off:off + 2 * LIMIT + 5]
                if len(key) < 2 * LIMIT + 5:
                    break
                for sign in (1, -1):
                    sc, pl = decode(c, word_end, key, sign)
                    if sc > best[0]:
                        best = (sc, f"{name} off={off} sign={sign:+d}: " + " ".join(lp.to_latin(pl[a:b]) for a, b in spans)[:100])
        print(f"sec {k:2d} page {jpg:2d}: {best[0]:3d}/{tot} = {best[0]/max(1,tot):.0%}  {best[1]}")
        sys.stdout.flush()
