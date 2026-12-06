"""Five key places per word from ONE number per word: its digits in base 29.
The five-apart echo says: inside a word the alphabet of place j comes back at place j + 5, and the
alphabets are new for every word.  A number below 29^5 = 20,511,149 has exactly five base-29 digits.
Model: word w takes the number f(w + offset); place j of the word is keyed by digit (j mod 5) of it
(lowest digit first, or highest of five first).  The earlier word sweeps took five consecutive stream
VALUES per word (law A) or one value mod 29 per word (law D); the digits of one large value were
never tried.
f: the main and one-level streams, plus squares, cubes, products of neighbours and a^n mod 29^5.
Tests per section and for sections 7-15 as one text (word number running through): any tableau,
key subtracted, key added (section_sweep.tests); offsets 0-599 words and the four digit rotations.
Usage: digit_key_sweep.py control | part parts"""
import sys, os, time
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from solved import S
from words2 import word_spans2
import section_sweep as SS
N = 29; M5 = N ** 5


def add_all():
    cs = []; A = []; place = []; w0 = 0
    for k in range(7, 16):
        c = np.array(lp.idx(S[k])); cs.append(c)
        for a, b in word_spans2(S[k]):
            j = np.arange(b - a) % 5
            A.append(5 * w0 + j); place.append(j); w0 += 1
    SS.DATA[0] = (np.concatenate(cs), {"A": np.concatenate(A)}, np.concatenate(place))


add_all()
SECS = [0] + SS.SECS


def digits(f, order):
    """f: sequence of non-negative ints (any size) -> interleaved stream E[5 w + j]."""
    v = [int(x) % M5 for x in f]
    d = np.array([[(x // N ** j) % N for j in range(5)] for x in v], dtype=np.int64)
    if order == "high first":
        d = d[:, ::-1]
    return d.ravel()


def extra(st):
    PRm = lp.primes(40000)
    PRm = np.array(PRm[:9000], dtype=object); n = np.arange(1, 9001).astype(object)
    out = {"n^2": n ** 2, "n^3": n ** 3, "n^4": n ** 4, "p_n^2": PRm ** 2, "p_n^3": PRm ** 3, "p_n * p_(n+1)": PRm[:-1] * PRm[1:],
           "p_n * p_(n+1) * p_(n+2)": PRm[:-2] * PRm[1:-1] * PRm[2:], "n * p_n": n * PRm, "n^2 * p_n": n * n * PRm, "p_n^2 - 1": PRm ** 2 - 1,
           "(p_n - 1)^2": (PRm - 1) ** 2, "(p_n - 1) * (p_(n+1) - 1)": (PRm[:-1] - 1) * (PRm[1:] - 1), "3301 * p_n": 3301 * PRm, "1033 * p_n": 1033 * PRm,
           "3301 * n": 3301 * n, "p_n * p_n reversed digits": np.array([int(str(int(p))[::-1]) * int(p) for p in PRm], dtype=object)}
    for a in (2, 3, 5, 7, 10, 28, 30, 1033, 3301):
        x = 1; seq = []
        for _ in range(9000):
            x = x * a % M5; seq.append(x)
        out[f"{a}^n mod 29^5"] = np.array(seq, dtype=object)
    fa, fb = 0, 1; fib = []
    for _ in range(9000):
        fib.append(fb % M5); fa, fb = fb, fa + fb
    out["Fibonacci mod 29^5"] = np.array(fib, dtype=object)
    if os.environ.get("DIGIT_EXTRA2"):
        out = {}
        for e in (4, 5, 6, 7):
            out[f"n^{e}"] = n ** e; out[f"p_n^{e}"] = PRm ** e
        out["n^n mod 29^5"] = np.array([pow(int(x), int(x), M5) for x in n], dtype=object)
        out["p_n^n mod 29^5"] = np.array([pow(int(p), int(x), M5) for p, x in zip(PRm, n)], dtype=object)
        out["n^(p_n) mod 29^5"] = np.array([pow(int(x), int(p), M5) for p, x in zip(PRm, n)], dtype=object)
        out["p_n^(p_n) mod 29^5"] = np.array([pow(int(p), int(p), M5) for p in PRm], dtype=object)
        out["n * 2^n"] = np.array([int(x) * pow(2, int(x), M5) for x in n], dtype=object)
        for a in list(range(4, 28)) + [29 + 1, 31, 37, 59, 109, 113, 761, 3299, 2053439759]:
            x = 1; seq = []
            for _ in range(9000):
                x = x * a % M5; seq.append(x)
            out[f"{a}^n mod 29^5"] = np.array(seq, dtype=object)
        for nm, (a0, a1, a2) in (("Lucas", (2, 1, None)), ("tribonacci", (0, 0, 1)), ("Pell", (0, 1, None))):
            seq = [a0, a1] + ([a2] if a2 is not None else [])
            while len(seq) < 9000:
                seq.append((seq[-1] + seq[-2] + seq[-3]) % M5 if nm == "tribonacci" else ((2 * seq[-1] + seq[-2]) % M5 if nm == "Pell" else (seq[-1] + seq[-2]) % M5))
            out[nm + " mod 29^5"] = np.array(seq, dtype=object)
        cat = [1]
        for i in range(1, 9000):
            cat.append(cat[-1] * 2 * (2 * i - 1) // (i + 1))
        out["Catalan mod 29^5"] = np.array([x % M5 for x in cat], dtype=object)
        cb = [1]
        for i in range(1, 9000):
            cb.append(cb[-1] * 2 * (2 * i - 1) // i)
        out["C(2n, n) mod 29^5"] = np.array([x % M5 for x in cb], dtype=object)
        out["3301 * n^2"] = 3301 * n * n; out["3301^2 * p_n"] = 3301 * 3301 * PRm; out["1033 * 3301 * p_n"] = 1033 * 3301 * PRm
        out["p_n * (p_n - 1)"] = PRm * (PRm - 1); out["p_n * (p_n + 1)"] = PRm * (PRm + 1); out["p_n * p_(n+2)"] = PRm[:-2] * PRm[2:]
        out["(p_n - 1) * (p_n + 1) * n"] = (PRm - 1) * (PRm + 1) * n; out["n * (n + 1) * (2n + 1) / 6"] = n * (n + 1) * (2 * n + 1) // 6
        out["sum of cubes of primes"] = np.cumsum(PRm ** 3); out["sum of n^3"] = np.cumsum(n ** 3); out["sum of p_n * n"] = np.cumsum(PRm * n)
        out["product of primes mod 29^5 (no 29)"] = np.array([0] * 9000, dtype=object)
        x = 1
        for i, p in enumerate(PRm):
            if int(p) != 29:
                x = x * int(p) % M5
            out["product of primes mod 29^5 (no 29)"][i] = x
        x = 1; fac = []
        for i in range(1, 9001):
            y = i
            while y % 29 == 0:
                y //= 29
            x = x * y % M5; fac.append(x)
        out["n! without factors 29, mod 29^5"] = np.array(fac, dtype=object)
        return out
    cum = np.cumsum(PRm); out["sum of primes to p_n"] = cum
    out["sum of primes squared"] = np.cumsum(PRm ** 2)
    return out


if __name__ == "__main__":
    t0 = time.time(); rng = np.random.default_rng(9)
    import section_affine as SA
    if os.environ.get("DIGIT_EXTRA2"):
        st = extra({})
    else:
        st = {k: np.asarray(v, dtype=object) for k, v in SA.streams_all(t0).items()}
        st.update(extra(st))
    if sys.argv[1] == "control":
        from fingerprint import prose_corpus
        f = st["p_n^2"]; E = digits(f, "low first")
        for k in (12, 0):
            c, idx, place = SS.DATA[k]; nr = len(c)
            eng = np.array(prose_corpus("runes", "train")[:nr]); nulls = rng.random(nr) < 0.10
            TAB = np.array([rng.permutation(N) for _ in range(N)])
            key = E[5 * 300 + idx["A"]]
            saved = c.copy()
            for kind, enc in (("any tableau", TAB[key, eng]), ("added key", (eng + key) % N)):
                c[:] = np.where(nulls, rng.integers(0, N, nr), enc)
                tab, mi, pl = SS.tests(E, c, idx["A"], 3000)
                for nm, z in (("tab", tab), ("minus", mi), ("plus", pl)):
                    zz = (z - np.median(z)) / (np.std(z[z < np.percentile(z, 99)]) + 1e-9)
                    print(f"control section {k}, digits of p_n^2 at word offset 300, {kind}, 10 % fillers, test {nm}: {zz.max():.1f} at stream offset {int(zz.argmax())} (expected 1500), next {np.sort(zz)[-2]:.1f}")
            c[:] = saved
        print(f"[{time.time() - t0:.0f}s]"); sys.exit()
    part, parts = int(sys.argv[1]), int(sys.argv[2])
    names = sorted(st)[part::parts]
    streams = {}
    acc = SS.Acc()
    for i, name in enumerate(names):
        f = st[name]
        if len(f) < 700:
            continue
        for order in ("low first", "high first"):
            E = digits(f[:9000], order)
            for k in SECS:
                c, idx, place = SS.DATA[k]; n = idx["A"]
                m = min(3000, len(E) - int(n.max()) - 1)
                if m < 5:
                    continue
                tab, mi, pl = SS.tests(E, c, n, m)
                for nm, z in (("tab", tab), ("minus", mi), ("plus", pl)):
                    acc.add((k, "A", nm), z, f"digits of {name}, {order}")
        if (i + 1) % 5 == 0:
            print(f"  {i + 1} / {len(names)} streams  [{time.time() - t0:.0f}s]"); sys.stdout.flush()
    acc.report(f"base-29 digits of one number per word, part {part}/{parts} (section 0 = sections 7-15 as one text)")
    print(f"[{time.time() - t0:.0f}s]")
