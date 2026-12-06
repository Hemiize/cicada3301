"""Hypothesis H5: inside one word the key repeats every 5 runes (k_(j+5) = k_j).
Then the differences c_(j+g) - c_j inside a word, at g = 5, are differences of two
plaintext runes of the same word, g places apart.  English gives a known, non-flat
histogram for that (taken from the words of Emerson's Essays, both spellings).
For every lag g: fit the share lam of slots that follow the English histogram (maximum
likelihood, both signs), log-likelihood gain over flat, and the same for 300 texts in
which the runes inside every word are shuffled (keeps the words, destroys the lag)."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
from words2 import word_spans2, text_words, rune_spell, plain_spell
N = 29
rng = np.random.default_rng(5)
W = text_words(os.path.join(os.path.dirname(__file__), "..", "data", "texts", "emerson_essays1.txt"))


def eng_hist(spell, g):
    h = np.full(N, 0.5)
    for w in W:
        w = spell(w)
        for j in range(len(w) - g):
            h[(w[j + g] - w[j]) % N] += 1
    return h / h.sum()


words = []
for k in range(7, 16):
    c = np.array(lp.idx(S[k]))
    words += [c[a:b] for a, b in word_spans2(S[k])]


def diffs(ws, g):
    out = []
    for w in ws:
        if len(w) > g:
            out.append((w[g:] - w[:-g]) % N)
    return np.concatenate(out) if out else np.zeros(0, dtype=np.int64)


def fit(h, q):
    """h: counts of differences; q: English histogram.  Best lam in [0, 1] and gain in log-likelihood."""
    best = (0.0, 0.0)
    for lam in np.linspace(0.02, 1, 50):
        ll = float((h * np.log(lam * q * N + (1 - lam))).sum())
        if ll > best[1]:
            best = (lam, ll)
    return best


for name, spell in (("rune spelling", rune_spell), ("letter spelling", plain_spell)):
    print(name)
    for g in range(1, 9):
        q = eng_hist(spell, g)
        d = diffs(words, g)
        res = []
        for sign in (1, -1):
            h = np.bincount((sign * d) % N, minlength=N).astype(float)
            res.append(fit(h, q) + (sign,))
        lam, gain, sign = max(res, key=lambda x: x[1])
        sims = []
        for _ in range(300):
            sw = [rng.permutation(w) for w in words]
            ds = diffs(sw, g)
            sims.append(max(fit(np.bincount((s * ds) % N, minlength=N).astype(float), q)[1] for s in (1, -1)))
        sims = np.array(sims)
        chi = float(((np.bincount(d, minlength=N) - len(d) / N) ** 2 / (len(d) / N)).sum())
        print(f"  lag {g}: {len(d)} slots, zero bin {100 * np.mean(d == 0):.2f} % (English {100 * q[0]:.2f} %), chi2 vs flat {chi:.1f};"
              f" best share {lam:.2f} (sign {sign:+d}), gain {gain:.2f}; shuffled words: mean {sims.mean():.2f}, 95 % {np.quantile(sims, 0.95):.2f}, max {sims.max():.2f}, P = {np.mean(sims >= gain):.3f}")
        sys.stdout.flush()
