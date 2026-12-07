"""Pattern words under the five-cycle model.
If a word is enciphered with five alphabets used in turn, two places five apart show the same rune exactly when the
plaintext has the same rune there.  So every cipher word of six runes or more fixes an equality pattern for its
plaintext word.  For the words that carry echoes: which English words fit (rune spelling and letter spelling)?
And over all long words: how likely is the observed set of patterns under English against chance?"""
import sys, os, math
import numpy as np
from collections import defaultdict
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
import cumsum_key as CK
from words2 import rune_spell, plain_spell


def pattern(x):
    """tuple of booleans for the pairs (j, j+5), j = 0 .. L-6"""
    return tuple(x[j] == x[j + 5] for j in range(len(x) - 5))


def load(maxn=120000):
    W = []
    with open("../downloads/wordfreq/count_1w.txt", encoding="utf-8") as f:
        for k, line in enumerate(f):
            if k >= maxn: break
            w, n = line.split(); W.append((w.upper(), int(n)))
    return W


if __name__ == "__main__":
    Ly = CK.layout(); c = Ly["c"]; w = Ly["w"]
    starts = np.r_[0, np.flatnonzero(np.diff(w)) + 1]; lens = np.diff(np.r_[starts, len(c)])
    cw = [tuple(c[s:s + l]) for s, l in zip(starts, lens)]
    W = load()
    for name, spell in (("rune spelling", rune_spell), ("letter spelling", plain_spell)):
        by = defaultdict(lambda: defaultdict(float)); ex = defaultdict(lambda: defaultdict(list)); tot = defaultdict(float)
        for word, n in W:
            try:
                x = tuple(spell(word))
            except Exception:
                continue
            L = len(x)
            if L < 6 or L > 14: continue
            p = pattern(x); by[L][p] += n; tot[L] += n
            if len(ex[L][p]) < 12: ex[L][p].append(word)
        print(f"== {name} ==")
        # log-likelihood of the observed patterns: English against chance
        llE = llR = 0.0; nw = 0; rows = []
        for x in cw:
            L = len(x)
            if L < 6 or L > 14 or tot[L] == 0: continue
            p = pattern(x); k = sum(p); m = len(p)
            pe = (by[L].get(p, 0.0) + 0.5 * tot[L] * 1e-6) / (tot[L] * (1 + 0.5e-6 * 2 ** m))
            pr = (1 / 29) ** k * (28 / 29) ** (m - k)
            llE += math.log(pe); llR += math.log(pr); nw += 1
            if k >= 1: rows.append((k, L, x, p, pe, pr))
        print(f"{nw} words of 6 to 14 runes; log-likelihood of their patterns: English {llE:.1f}, chance {llR:.1f}, difference {llE - llR:+.1f}")
        # half model: a word follows the cycle with probability f
        for f in (0.25, 0.5, 0.75):
            ll = 0.0
            for x in cw:
                L = len(x)
                if L < 6 or L > 14 or tot[L] == 0: continue
                p = pattern(x); k = sum(p); m = len(p)
                pe = (by[L].get(p, 0.0) + 0.5 * tot[L] * 1e-6) / (tot[L] * (1 + 0.5e-6 * 2 ** m)); pr = (1 / 29) ** k * (28 / 29) ** (m - k)
                ll += math.log(f * pe + (1 - f) * pr)
            print(f"   mixture, share {f} of the words follow the cycle: {ll - llR:+.1f} against chance")
        rows.sort(key=lambda r: (-r[0], r[4] / r[5]))
        print("words with two or more echoes, and the English words that fit:")
        for k, L, x, p, pe, pr in rows:
            if k < 2: continue
            print(f"  {'-'.join(lp.LAT[t] for t in x)}  (L{L}, {k} echoes): English share {pe:.2e}, chance {pr:.2e}; fits: {', '.join(ex[L].get(p, [])[:10]) or 'none'}")
        one = [r for r in rows if r[0] == 1]
        print(f"words with one echo: {len(one)}; of these with English share below a tenth of chance: {sum(1 for r in one if r[4] < 0.1 * r[5])}")
        # English distribution of the number of echoes per word, against observed
        for L in range(6, 13):
            obs = np.bincount([sum(pattern(x)) for x in cw if len(x) == L], minlength=4)[:4]
            e = np.zeros(4)
            for p, n in by[L].items(): e[min(sum(p), 3)] += n
            e = e / max(e.sum(), 1)
            m = L - 5; ch = [math.comb(m, k) * (1 / 29) ** k * (28 / 29) ** (m - k) for k in range(3)]
            print(f"  L{L}: observed words with 0/1/2/3+ echoes {obs.tolist()}; English shares {np.round(e, 3).tolist()}; chance {np.round(ch, 3).tolist()}")
