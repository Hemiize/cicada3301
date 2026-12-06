"""Battery of classical attacks on the unsolved Liber Primus sections (7-15).
Scores every candidate by IoC and by dictionary-word coverage on the real word
boundaries; prints anything that rises above the noise floor."""
import sys, os, math
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import word_spans, CANON, S, run as run_solved

UNSOLVED = list(range(7, 16))
N = 29


def coverage(p, spans):
    tot = hit = 0
    for a, b in spans:
        w = lp.to_latin(p[a:b]).replace("ING", "NG")
        tot += b - a
        if b - a >= 2 and w in CANON:
            hit += b - a
    return hit / max(1, tot)


# ---------- streams ----------
def totient(n):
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


def digits(expr, n):
    from decimal import Decimal, getcontext
    getcontext().prec = n + 10
    if expr == "pi":
        # Machin
        def arctan(x):
            x = Decimal(1) / x; s = t = x; k = 1; x2 = x * x
            while True:
                t *= -x2; k += 2; d = t / k
                if d == 0: break
                s += d
            return s
        v = 16 * arctan(5) - 4 * arctan(239)
    elif expr == "e":
        v, t, k = Decimal(1), Decimal(1), 1
        while t > Decimal(10) ** -(n + 5):
            t /= k; v += t; k += 1
    elif expr == "sqrt2":
        v = Decimal(2).sqrt()
    elif expr == "phi":
        v = (1 + Decimal(5).sqrt()) / 2
    s = str(v).replace(".", "")
    return [int(ch) for ch in s[:n]]


L = 4000
PR = lp.primes(L + 400)
fib = [1, 1]
while len(fib) < L + 400:
    fib.append((fib[-1] + fib[-2]) % (29 * 1000003))
STREAMS = {
    "primes": PR,
    "primes-1 (totient)": [p - 1 for p in PR],
    "primes+1": [p + 1 for p in PR],
    "phi(n)": [totient(n) for n in range(1, L + 400)],
    "n": list(range(L + 400)),
    "n^2": [n * n for n in range(L + 400)],
    "triangular": [n * (n + 1) // 2 for n in range(L + 400)],
    "fibonacci": fib,
    "3301^n": [pow(3301, n, 29) for n in range(L + 400)],
    "1033^n": [pow(1033, n, 29) for n in range(L + 400)],
    "pi digits": digits("pi", L + 400),
    "e digits": digits("e", L + 400),
    "sqrt2 digits": digits("sqrt2", L + 400),
    "phi digits": digits("phi", L + 400),
    "prime gaps": [b - a for a, b in zip(PR, PR[1:])],
    "phi(prime) of gematria-prime idx": [lp.PRIME[n % 29] - 1 for n in range(L + 400)],
}


def plain_book():
    out = []
    for k, (name, skips, text, cov) in run_solved().items():
        out += lp.idx(S[k]) if name == "plaintext" else []
    return out


def solved_plain_runes():
    """Plaintext rune indices of all solved sections, in book order."""
    import solved
    res = []
    for k in sorted(solved.RECIPES):
        c = lp.idx(S[k]); spans = word_spans(S[k])
        name, fn = solved.RECIPES[k]
        if fn is None:
            sc, order, kk, p = solved.solve_section3(c, spans)
        else:
            sk = solved.find_skips(c, spans, solved.KEYFN[k]) if "unencrypted" in name else []
            p = fn(c, sk)
        res += p
    return res


def apply(c, key, sign, pre_atbash, post_atbash):
    x = lp.atbash(c) if pre_atbash else c
    p = [(a + sign * k) % N for a, k in zip(x, key)]
    return lp.atbash(p) if post_atbash else p


def report(tag, p, spans, best):
    i, cv = lp.ioc(p), coverage(p, spans)
    if i > best[0][0]:
        best[0] = (i, tag)
    if cv > best[1][0]:
        best[1] = (cv, tag)


def attack_section(k, book_key):
    c = lp.idx(S[k])
    spans = word_spans(S[k])
    n = len(c)
    best = [(0, ""), (0, "")]
    # 1) periodic Vigenere: average column IoC per period
    per = []
    for P in range(1, 120):
        cols = [c[i::P] for i in range(P)]
        per.append((sum(lp.ioc(col) for col in cols) / P, P))
    per.sort(reverse=True)
    # 2) running-key streams with offsets and sign/atbash variants
    for name, st in STREAMS.items():
        for off in range(0, 300):
            key = st[off:off + n]
            if len(key) < n:
                break
            for sign in (1, -1):
                for pre in (0, 1):
                    for post in (0, 1):
                        if pre and post:
                            continue
                        p = apply(c, key, sign, pre, post)
                        report(f"{name} off={off} sign={sign:+d} pre_atb={pre} post_atb={post}", p, spans, best)
    # 3) running key = the book's own solved plaintext, any offset
    for off in range(0, len(book_key) - 1):
        key = (book_key[off:] + book_key[:off])
        key = (key * (n // len(key) + 2))[:n]
        for sign in (1, -1):
            p = apply(c, key, sign, 0, 0)
            report(f"book-plaintext key off={off} sign={sign:+d}", p, spans, best)
    # 4) autokeys driven by gematria primes
    variants = {}
    for sign in (1, -1):
        # ciphertext autokey via prime value of previous cipher rune
        variants[f"ct-autokey prime(c[i-1]) sign={sign:+d}"] = [c[0]] + [(c[i] + sign * lp.PRIME[c[i - 1]]) % N for i in range(1, n)]
        variants[f"ct-autokey phi(prime(c[i-1])) sign={sign:+d}"] = [c[0]] + [(c[i] + sign * (lp.PRIME[c[i - 1]] - 1)) % N for i in range(1, n)]
        for start in range(N):
            for mode in ("p", "phi(p)", "idx"):
                out, prev = [], start
                for x in c:
                    kv = {"p": lp.PRIME[prev], "phi(p)": lp.PRIME[prev] - 1, "idx": prev}[mode]
                    y = (x + sign * kv) % N
                    out.append(y); prev = y
                variants[f"pt-autokey {mode}(p[i-1]) start={start} sign={sign:+d}"] = out
    for tag, p in variants.items():
        report(tag, p, spans, best)
    return per[:3], best


if __name__ == "__main__":
    book = solved_plain_runes()
    print(f"book key length {len(book)} runes; English-in-runes IoC ~1.73, random 1.00\n")
    for k in UNSOLVED:
        per, best = attack_section(k, book)
        print(f"section {k} ({len(lp.idx(S[k]))} runes)")
        print("  best Vigenere periods (col IoC, period):", [(round(a, 3), b) for a, b in per])
        print(f"  best IoC      : {best[0][0]:.3f}  <- {best[0][1]}")
        print(f"  best coverage : {best[1][0]:.1%}  <- {best[1][1]}")
        sys.stdout.flush()
