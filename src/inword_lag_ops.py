"""Same test as inword_lag_fit.py (key repeats every 5 runes inside a word), for other ways of
combining key and plaintext than adding: multiplying mod 29 (runes numbered 0..28 or 1..29;
compared through discrete logarithms, zero left out), XOR of the 5-bit numbers, and
subtracting the Gematria prime values mod 29 / 109 / 113."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
from words2 import word_spans2, text_words, rune_spell
N = 29
rng = np.random.default_rng(5)
W = [np.array(rune_spell(w)) for w in text_words(os.path.join(os.path.dirname(__file__), "..", "data", "texts", "emerson_essays1.txt"))]
words = []
for k in range(7, 16):
    c = np.array(lp.idx(S[k]))
    words += [c[a:b] for a, b in word_spans2(S[k])]
dlog = np.full(N, -1); x = 1
for e in range(28):
    dlog[x] = e; x = x * 2 % N
PR = np.array(lp.PRIME)


def rel(ws, g, op):
    out = []
    for w in ws:
        if len(w) <= g:
            continue
        a, b = w[:-g], w[g:]
        if op == "mul0" or op == "mul1":
            a, b = ((a, b) if op == "mul0" else ((a + 1) % N, (b + 1) % N))
            ok = (a != 0) & (b != 0)
            out.append((dlog[b[ok]] - dlog[a[ok]]) % 28)
        elif op == "xor":
            out.append(a ^ b)
        else:
            m = int(op[5:]); out.append((PR[b] - PR[a]) % m)
    return np.concatenate(out)


def fit(h, q):
    n = len(q); best = (0.0, 0.0)
    for lam in np.linspace(0.02, 1, 50):
        ll = float((h * np.log(lam * q * n + (1 - lam))).sum())
        if ll > best[1]:
            best = (lam, ll)
    return best


for op, size in (("mul0", 28), ("mul1", 28), ("xor", 32), ("prime29", 29), ("prime109", 109), ("prime113", 113)):
    for g in (4, 5, 6):
        e = rel(W, g, op); q = (np.bincount(e, minlength=size) + 0.5); q = q / q.sum()
        base = rel([rng.permutation(w) for w in words for _ in range(20)], g, op)      # what unrelated runes of the cipher give
        qb = (np.bincount(base, minlength=size) + 0.5); qb = qb / qb.sum()
        d = rel(words, g, op)
        res = []
        for sign in (1, -1):
            dd = d if op == "xor" else (sign * d) % size
            h = np.bincount(dd, minlength=size).astype(float)
            res.append(fit(h * 1.0, q / (qb * size)) + (sign,))
        lam, gain, sign = max(res, key=lambda t: t[1])
        sims = []
        for _ in range(200):
            ds = rel([rng.permutation(w) for w in words], g, op)
            sims.append(max(fit(np.bincount(ds if op == "xor" else (s * ds) % size, minlength=size).astype(float), q / (qb * size))[1] for s in (1, -1)))
        sims = np.array(sims)
        print(f"{op:9s} lag {g}: {len(d)} slots, share {lam:.2f}, gain {gain:.2f}; shuffled words 95 % {np.quantile(sims, .95):.2f}, max {sims.max():.2f}, P = {np.mean(sims >= gain):.3f}")
        sys.stdout.flush()
