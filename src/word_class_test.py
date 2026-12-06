"""One key symbol per word?  Key-free and tableau-free test.
If every word is enciphered under one of K word keys (K = 29 for a key rune per word) and the
key fixes the alphabets of all places of the word, two words with the same key agree at two
places at once more often than chance.  Statistic: number of word pairs that have the same
rune at place i AND at place j (i, j not adjacent, counted from the word start and from the
word end), against the same count with the runes of place j dealt out to the words at random
(300 times).  With K classes the surplus is about (1/K) * ((0.065/0.0345)^2 - 1) = 9 % for K = 29.
Control: English words, 29 keys chosen at random per word, each key = a set of 8 random
alphabets (one per place), 10 % nulls."""
import sys, os, itertools
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
from words2 import word_spans2, text_words, rune_spell
N = 29
rng = np.random.default_rng(23)


def both(a, b):
    t = np.bincount(a * N + b, minlength=N * N).astype(np.int64)
    return int((t * (t - 1)).sum() // 2)


def test(ws, label, nperm=300, width=6):
    tot_z = []; rows = []
    for mode in ("start", "end"):
        for i, j in itertools.combinations(range(width), 2):
            if j - i < 2:
                continue
            sel = [w if mode == "start" else w[::-1] for w in ws if len(w) > j]
            if len(sel) < 300:
                continue
            a = np.array([w[i] for w in sel]); b = np.array([w[j] for w in sel])
            real = both(a, b)
            sim = np.array([both(a, b[rng.permutation(len(b))]) for _ in range(nperm)])
            z = (real - sim.mean()) / sim.std()
            rows.append((z, mode, i, j, len(sel), real, sim.mean())); tot_z.append(z)
    rows.sort(reverse=True)
    tz = np.array(tot_z)
    print(f"{label}: {len(rows)} place pairs; mean z {tz.mean():+.2f}, sum/sqrt(n) {tz.sum() / np.sqrt(len(tz)):+.2f}; largest: " +
          "; ".join(f"{r[1]} ({r[2]},{r[3]}) z {r[0]:+.1f} ({r[5]} vs {r[6]:.0f}, {r[4]} words)" for r in rows[:4]))
    sys.stdout.flush()


words = []
for k in range(7, 16):
    c = np.array(lp.idx(S[k])); words += [c[a:b] for a, b in word_spans2(S[k])]
EW = [np.array(rune_spell(w)) for w in text_words(os.path.join(os.path.dirname(__file__), "..", "data", "texts", "emerson_essays1.txt"))]
EW = [w for w in EW if len(w)][30000:32896]
for K in (29, 100, 400):
    KEYS = np.array([[rng.permutation(N) for _ in range(5)] for _ in range(K)])
    ctl = []
    for w in EW:
        w2 = []
        for x in w:
            while rng.random() < 0.10:
                w2.append(-1)
            w2.append(x)
        w = np.array(w2); k = rng.integers(0, K)
        ctl.append(np.where(w < 0, rng.integers(0, N, len(w)), KEYS[k, np.arange(len(w)) % 5, np.where(w < 0, 0, w)]))
    test(ctl, f"control, {K} word keys", nperm=100)
test(words, "real text, sections 7-15")
