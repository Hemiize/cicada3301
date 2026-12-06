"""What would the text look like if the key repeated every 5 runes inside a word?
Simulated ciphers on English words (Emerson, rune spelling, 2,896 words per trial):
  add   - a fresh random 5-rune key per word, added, cycled inside the word
  perm  - a fresh random set of 5 substitution alphabets per word, cycled
each with and without 10 % random null runes (a null uses up a key place).
Printed for the real text and the simulations: share of equal runes 5 apart inside a word,
number of rune pairs repeated 5 later inside a word, and the likelihood gain of the
English difference histogram (see inword_lag_fit.py)."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
from words2 import word_spans2, text_words, rune_spell
import inword_lag_fit as F          # reuses eng_hist, diffs, fit and the real words (prints its own table first)
N = 29
rng = np.random.default_rng(11)
EW = [np.array(rune_spell(w)) for w in F.W]
EW = [w for w in EW if len(w)]
q = F.eng_hist(rune_spell, 5)


def measure(ws):
    d = F.diffs(ws, 5)
    pairs = 0
    for w in ws:
        if len(w) > 6:
            m = w[5:] == w[:-5]
            pairs += int((m[1:] & m[:-1]).sum())
    gain = max(F.fit(np.bincount((s * d) % N, minlength=N).astype(float), q) for s in (1, -1))
    return 100 * np.mean(d == 0), pairs, gain[1], gain[0], len(d)


def encrypt(kind, nulls):
    start = rng.integers(0, len(EW) - 2896)
    out = []
    for w in EW[start:start + 2896]:
        if nulls:
            w2 = []
            for x in w:
                while rng.random() < nulls:
                    w2.append(-1)
                w2.append(x)
            w = np.array(w2)
        j = np.arange(len(w)) % 5
        if kind == "add":
            k = rng.integers(0, N, 5); c = (w + k[j]) % N
        else:
            P = np.array([rng.permutation(N) for _ in range(5)]); c = P[j, np.where(w < 0, 0, w)]
        c = np.where(w < 0, rng.integers(0, N, len(w)), c)
        out.append(c)
    return out


print()
print("real text: equal 5 apart %.2f %%, repeated pairs %d, gain %.2f (share %.2f), %d slots" % measure(F.words))
for kind in ("add", "perm"):
    for nulls in (0.0, 0.10):
        r = np.array([measure(encrypt(kind, nulls)) for _ in range(60)])
        print(f"{kind}, nulls {nulls:.2f}: equal 5 apart {r[:, 0].mean():.2f} % (5-95 %: {np.quantile(r[:, 0], .05):.2f}-{np.quantile(r[:, 0], .95):.2f}), "
              f"pairs {r[:, 1].mean():.1f} ({np.quantile(r[:, 1], .05):.0f}-{np.quantile(r[:, 1], .95):.0f}), "
              f"gain {r[:, 2].mean():.1f} ({np.quantile(r[:, 2], .05):.1f}-{np.quantile(r[:, 2], .95):.1f}), share {r[:, 3].mean():.2f}, slots {r[:, 4].mean():.0f}")
        sys.stdout.flush()
