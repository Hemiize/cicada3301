"""Which disturbance dilutes the five-apart echo: null runes or key skips?
Cipher simulated on English words: five fresh substitution alphabets per word, used in a cycle.
  nulls q : before each rune a random rune is inserted with probability q (it uses a key place)
  skips s : after each rune the cycle moves one extra place with probability s (no extra rune)
Spelling: runes (TH, NG, EA ... one rune) or letters (T-H, N-G ...).
Compared with the real text: equal runes g apart inside a word for g = 2..8 (found / slots)
and repeated pairs at g = 3, 4, 5; summary = sum of squared z over the nine numbers
(the simulation average is the expectation; 40 simulated texts of 2,896 words per model)."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
from words2 import word_spans2, text_words, rune_spell, plain_spell
N = 29
rng = np.random.default_rng(31)
TW = text_words(os.path.join(os.path.dirname(__file__), "..", "data", "texts", "emerson_essays1.txt"))
EW = {"runes": [np.array(rune_spell(w)) for w in TW], "letters": [np.array(plain_spell(w)) for w in TW]}
EW = {k: [w for w in v if len(w)] for k, v in EW.items()}
real = []
for k in range(7, 16):
    c = np.array(lp.idx(S[k])); real += [c[a:b] for a, b in word_spans2(S[k])]


def stats(ws):
    out = []
    for g in range(2, 9):
        h = n = 0
        for w in ws:
            if len(w) > g:
                h += int((w[g:] == w[:-g]).sum()); n += len(w) - g
        out += [h, n]
    for g in (3, 4, 5):
        h = 0
        for w in ws:
            if len(w) > g + 1:
                m = w[g:] == w[:-g]; h += int((m[1:] & m[:-1]).sum())
        out.append(h)
    out.append(float(np.mean([len(w) for w in ws])))
    return np.array(out, dtype=float)


def encrypt(words, q, s):
    out = []
    for w in words:
        P = np.array([rng.permutation(N) for _ in range(5)])
        c = []; k = 0
        for x in w:
            while q and rng.random() < q:
                c.append(int(rng.integers(0, N))); k += 1
            c.append(int(P[k % 5, x])); k += 1
            if s and rng.random() < s:
                k += 1
        out.append(np.array(c))
    return out


R = stats(real)
print("real text: equal g apart, g = 2..8: " + ", ".join(f"{100 * R[2 * i] / R[2 * i + 1]:.2f} %" for i in range(7)) + f"; pairs at 3, 4, 5: {R[14]:.0f}, {R[15]:.0f}, {R[16]:.0f}; mean word length {R[17]:.2f}")
for spell in ("runes", "letters"):
    for q, s in ((0, 0), (0.10, 0), (0.06, 0), (0, 0.07), (0, 0.13), (0, 0.20), (0.05, 0.07)):
        sims = []
        for _ in range(40):
            st = rng.integers(0, len(EW[spell]) - 2896)
            sims.append(stats(encrypt(EW[spell][st:st + 2896], q, s)))
        sims = np.array(sims)
        rate = sims[:, 0:14:2] / sims[:, 1:14:2]                       # per-lag rates
        rr = R[0:14:2] / R[1:14:2]
        se = np.sqrt(rate.mean(0) * (1 - rate.mean(0)) / R[1:14:2])
        z = (rr - rate.mean(0)) / se
        zp = (R[14:17] - sims[:, 14:17].mean(0)) / np.sqrt(np.maximum(sims[:, 14:17].mean(0), 0.5))
        chi = float((z[1:6] ** 2).sum() + (zp ** 2).sum())           # lags 3..7 and the three pair counts
        print(f"{spell:7s} nulls {q:.2f} skips {s:.2f}: " + ", ".join(f"{100 * x:.2f}" for x in rate.mean(0)) + f" %; pairs {sims[:, 14].mean():.1f}, {sims[:, 15].mean():.1f}, {sims[:, 16].mean():.1f}; "
              f"word length {sims[:, 17].mean():.2f}; z lags 3-7: " + " ".join(f"{x:+.1f}" for x in z[1:6]) + f"; misfit {chi:.1f}")
        sys.stdout.flush()
