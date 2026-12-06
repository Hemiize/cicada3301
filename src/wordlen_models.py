"""Word lengths of the unsolved text against the solved pages, under different spellings.
The cipher keeps the word breaks, so the lengths are plaintext lengths (plus fillers, if any).
Models for the unsolved histogram, built from the plaintext words of the solved sections and from
Emerson (LP rune spelling):
   runes          the LP spelling (TH, NG, EA, EO, OE, AE, IA as one rune)
   split X        the digraph rune X written with two runes (e.g. TH -> T H)
   letters        no digraph runes at all
   + fillers q    every rune followed by a filler rune with probability q
Score: chi-square of the unsolved histogram (lengths 1..12, 13+) against the model, and the share
of words with 1, 2, 3 runes.  Best q by minimum chi-square."""
import sys, os, re, itertools
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, solved
from solved import S
from words2 import word_spans2
DIG = ["TH", "NG", "EA", "EO", "OE", "AE", "IA"]
un = np.concatenate([[b - a for a, b in word_spans2(S[k])] for k in (7, 8, 9, 11, 12, 13, 14, 15)])
H = lambda L: np.bincount(np.minimum(np.asarray(L), 13), minlength=14)[1:].astype(float)
hu = H(un)
print(f"unsolved: {len(un)} words, mean length {un.mean():.3f}; shares 1: {hu[0] / len(un):.3f} 2: {hu[1] / len(un):.3f} 3: {hu[2] / len(un):.3f} 4: {hu[3] / len(un):.3f}")
# plaintext words of the solved sections as lists of rune indices
words = []
for k, (name, fn) in solved.RECIPES.items():
    c = lp.idx(S[k]); spans = solved.word_spans(S[k])
    if fn is None:
        p = solved.solve_section3(c, spans)[3]
    else:
        skips = solved.find_skips(c, spans, solved.KEYFN[k]) if "unencrypted" in name else []
        p = fn(c, skips)
    for a, b in word_spans2(S[k]):
        words.append(list(p[a:b]))
lat = [[lp.LAT[x] for x in w] for w in words]
print(f"solved pages: {len(lat)} words, mean length {np.mean([len(w) for w in lat]):.3f}")
from words2 import text_words, rune_spell
TW = text_words(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "texts", "emerson_essays1.txt"))
em = []
for w in TW[200:60200]:
    try:
        em.append([lp.LAT[x] for x in rune_spell(w)])
    except Exception:
        pass
print(f"Emerson: {len(em)} words, mean length {np.mean([len(w) for w in em]):.3f}")


def lengths(ws, split):
    return np.array([sum(2 if r in split else 1 for r in w) for w in ws])


def with_fillers(h, q, maxl=40):
    """histogram (probabilities over lengths 1..) after adding Binomial(L, q) fillers to a word of length L."""
    from math import comb
    out = np.zeros(maxl + 1)
    for L, pL in enumerate(h, start=1):
        if pL == 0:
            continue
        for j in range(0, L + 1):
            if L + j <= maxl:
                out[L + j] += pL * comb(L, j) * q ** j * (1 - q) ** (L - j)
    return out[1:]


def chi(model_p):
    m = np.zeros(13); m[:12] = model_p[:12]; m[12] = model_p[12:].sum()
    e = m * len(un)
    return float(((hu - e) ** 2 / np.maximum(e, 1e-9)).sum()), m


for label, ws in (("solved pages", lat), ("Emerson", em)):
    print(f"--- model words: {label}")
    for split in ([], ["TH"], ["TH", "NG"], ["TH", "EA"], ["TH", "NG", "EA"], DIG):
        L = lengths(ws, set(split))
        base = np.bincount(L, minlength=41)[1:41] / len(L)
        best = min(((chi(with_fillers(base, q))[0], q) for q in np.arange(0, 0.31, 0.01)))
        x0, m0 = chi(base); xb, mb = chi(with_fillers(base, best[1]))
        nm = "runes" if not split else ("letters" if split == DIG else "split " + "+".join(split))
        print(f"   {nm:18s} mean {L.mean():.3f}  chi2 {x0:7.1f} (shares 1/2/3: {m0[0]:.3f} {m0[1]:.3f} {m0[2]:.3f})   best fillers q = {best[1]:.2f}: chi2 {xb:6.1f} (shares {mb[0]:.3f} {mb[1]:.3f} {mb[2]:.3f}), mean {(L.mean() * (1 + best[1])):.3f}")
