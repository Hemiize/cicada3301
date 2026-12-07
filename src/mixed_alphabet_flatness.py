"""Does one keyed mixed alphabet, slid by a key that repeats every five runes inside the word, leave the
differences five apart flat?  Simulation: English words (rune spelling) in the even-sum word slots,
200 random alphabets, three variants (cipher alphabet mixed; both mixed; plain alphabet mixed only).
Statistic: chi-square of (rune j+5 - rune j) mod 29 over the 28 nonzero values.  The text: same statistic.
Output: mixed_alphabet_flatness.txt"""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
from words2 import rune_spell, text_words

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Ly = CK.layout(); c0 = Ly["c"].astype(int); n = len(c0); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L)
pos = np.arange(n) - first[wi]; N = 29


def stat(c, sel, lag=5):
    i = np.where((pos + lag < L[wi]) & sel[wi])[0]; d = (c[i + lag] - c[i]) % N
    h = np.bincount(d, minlength=N)[1:].astype(float); e = h.sum() / 28
    return float(((h - e) ** 2 / e).sum()), int(h.sum()), int((d == 0).sum())


if __name__ == "__main__":
    out = open(os.path.join(ROOT, "mixed_alphabet_flatness.txt"), "w", encoding="utf-8")

    def Pr(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); out.write(s + "\n"); out.flush()

    rng = np.random.default_rng(10)
    beta = np.add.reduceat(c0, first) % 2
    for name, sel in (("even-sum words", beta == 0), ("odd-sum words", beta == 1)):
        chi, m, z = stat(c0, sel); Pr(f"the text, {name}: chi-square {chi:.1f} on 27 over {m} unequal pairs ({z} equal)")
    toks = {}
    for wd in text_words(os.path.join(ROOT, "data/texts/emerson_essays1.txt")):
        try:
            r = rune_spell(wd)
        except Exception:
            continue
        toks.setdefault(len(r), []).append(np.asarray(r, dtype=int))
    sel = beta == 0; slots = [t for t in range(nw) if sel[t] and int(L[t]) in toks and L[t] >= 6]
    for variant in ("cipher alphabet mixed, plain in normal order", "both alphabets mixed (different)", "both mixed (the same alphabet)", "plain alphabet mixed, cipher in normal order", "no mixing: five shifts per word", "an unrelated random alphabet for every word and place (five per word)"):
        vals = []; zs = []
        for rep in range(200):
            A = rng.permutation(N); B = rng.permutation(N); x = c0.copy()
            for t in slots:
                l = int(L[t]); p = toks[l][rng.integers(len(toks[l]))]; j = np.arange(l) % 5
                if variant.startswith("an unrelated"):
                    P5 = np.stack([rng.permutation(N) for _ in range(5)]); x[first[t]:first[t] + l] = P5[j, p]; continue
                key = rng.integers(0, N, 5)[j]
                if variant.startswith("cipher"): y = A[(p + key) % N]
                elif variant.startswith("both alphabets"): y = A[(B[p] + key) % N]
                elif variant.startswith("both mixed (the same"): y = A[(np.argsort(A)[p] + key) % N]
                elif variant.startswith("plain"): y = (B[p] + key) % N
                else: y = (p + key) % N
                x[first[t]:first[t] + l] = y
            chi, m, z = stat(x, sel); vals.append(chi); zs.append(z)
        vals = np.array(vals)
        Pr(f"planted, {variant}: chi-square mean {vals.mean():.1f}, sd {vals.std():.1f}, 5th percentile {np.percentile(vals, 5):.1f}, smallest {vals.min():.1f}; share at or below the text's value: {(vals <= stat(c0, sel)[0]).mean():.3f}; equal pairs {np.mean(zs):.0f}")
