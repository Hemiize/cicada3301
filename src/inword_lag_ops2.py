"""As inword_lag_ops.py, but with the 'equal runes' bin taken out of both histograms: is there
any structure in the pairs of DIFFERENT runes five apart inside a word?  A key that is
added / multiplied / XORed and repeats every 5 runes would show here; a set of unrelated
alphabets would not."""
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


def rel(ws, g, op):
    out = []
    for w in ws:
        if len(w) <= g:
            continue
        a, b = w[:-g], w[g:]
        ne = a != b; a, b = a[ne], b[ne]
        if op == "add":
            out.append((b - a) % N)
        elif op in ("mul0", "mul1"):
            if op == "mul1":
                a, b = (a + 1) % N, (b + 1) % N
            ok = (a != 0) & (b != 0)
            out.append((dlog[b[ok]] - dlog[a[ok]]) % 28)
        else:
            out.append(a ^ b)
    return np.concatenate(out)


def fit(h, q):
    n = len(q); best = (0.0, 0.0)
    for lam in np.linspace(0.02, 1, 50):
        ll = float((h * np.log(np.maximum(lam * q + (1 - lam), 1e-12))).sum())
        if ll > best[1]:
            best = (lam, ll)
    return best


def run(ws, label, nsim=200):
    for op, size in (("add", 29), ("mul0", 28), ("mul1", 28), ("xor", 32)):
        for g in (5,):
            e = rel(W, g, op); q = np.bincount(e, minlength=size) + 0.5
            base = rel([rng.permutation(w) for w in ws for _ in range(20)], g, op)
            qb = np.bincount(base, minlength=size) + 0.5
            ok = np.bincount(base, minlength=size) > 0
            ratio = np.where(ok, (q / q[ok].sum()) / (qb / qb[ok].sum()), 1.0)
            d = rel(ws, g, op)
            signs = (1,) if op == "xor" else (1, -1)
            gain = max(fit(np.bincount(d if op == "xor" else (s * d) % size, minlength=size).astype(float), ratio) for s in signs)
            sims = []
            for _ in range(nsim):
                ds = rel([rng.permutation(w) for w in ws], g, op)
                sims.append(max(fit(np.bincount(ds if op == "xor" else (s * ds) % size, minlength=size).astype(float), ratio)[1] for s in signs))
            sims = np.array(sims)
            print(f"{label}: {op:5s} lag {g}: {len(d)} unequal pairs, share {gain[0]:.2f}, gain {gain[1]:.2f}; shuffled words 95 % {np.quantile(sims, .95):.2f}, max {sims.max():.2f}, P = {np.mean(sims >= gain[1]):.3f}")
            sys.stdout.flush()


run(words, "real text")
# controls: English words, fresh 5 keys per word, 10 % nulls, key added / multiplied
EW = [w for w in W if len(w)]
for kind in ("add", "mul0"):
    start = 20000; out = []
    for w in EW[start:start + 2896]:
        w2 = []
        for x in w:
            while rng.random() < 0.10:
                w2.append(-1)
            w2.append(x)
        w = np.array(w2); j = np.arange(len(w)) % 5
        if kind == "add":
            k = rng.integers(0, N, 5); c = (w + k[j]) % N
        else:
            k = rng.integers(1, N, 5); c = (w * k[j]) % N
        out.append(np.where(w < 0, rng.integers(0, N, len(w)), c))
    run(out, f"control ({kind}, 10 % nulls)", nsim=60)
