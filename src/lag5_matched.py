"""Matched-filter test for KEY REUSE five apart inside words when only a fraction f of the pairs share a key.
If c = a * p + k (any multiplier a, key k shared by places j and j + 5 of a word), the difference
c_j - c_(j+5) = a * (p_j - p_(j+5)).  The echo (difference zero) is at half the English strength, so maybe
only half of the pairs share a key; the chi-square tests used before lose three quarters of their power then.
Matched filter: T = sum over the non-zero differences of log-ratio weights w(d) = D(d) - mean, D = the English
distribution of non-zero differences five apart inside words; z against a flat null.
All 28 multipliers a (a = 28 is the Beaufort sign), English in rune and in letter spelling.
Power: English with fresh keys per word, a fraction f of the words keep the five-cycle, the rest get a fresh
key at every place; f = 1, 0.5, 0.3."""
import sys, os, re
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from solved import S
from words2 import word_spans2, rune_spell, plain_spell
N = 29


def diffs(words):
    d = []
    for w in words:
        for j in range(len(w) - 5):
            d.append((w[j] - w[j + 5]) % N)
    return np.array(d)


def zfilter(d, D):
    """D: distribution over differences 1..28 (sums to 1). returns z of the matched filter on non-zero d"""
    d = d[d != 0]; w = D - D.mean(); n = len(d)
    T = w[d - 1].sum(); var = n * (w ** 2).mean()
    return T / np.sqrt(var)


if __name__ == "__main__":
    rng = np.random.default_rng(31)
    real = []
    for k in range(7, 16):
        r = lp.idx(S[k]); real += [list(r[a:b]) for a, b in word_spans2(S[k])]
    raw = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "texts", "emerson_essays1.txt"), encoding="utf-8", errors="ignore").read()
    raw = raw[raw.find("*** START"):raw.find("*** END")].upper(); words = re.findall(r"[A-Z]+", raw)[30:]
    dr = diffs(real)
    print(f"real pages: {len(dr)} pairs, {int((dr == 0).sum())} equal")
    for nm, sp in (("rune spelling", rune_spell), ("letter spelling", plain_spell)):
        eng = []
        for w in words:
            try:
                eng.append(sp(w))
            except Exception:
                pass
        de = diffs(eng[:50000]); de = de[de != 0]; D = np.bincount(de, minlength=N)[1:] / len(de)
        zs = []
        for a in range(1, N):
            Da = np.zeros(28)
            for d in range(1, N):
                Da[(a * d) % N - 1] = D[d - 1]
            zs.append((zfilter(dr, Da), a))
        zs.sort(reverse=True)
        print(f"{nm}: English non-zero differences range {D.min() * 28:.2f} to {D.max() * 28:.2f} of flat; real pages, 28 multipliers: z at a = 1: {[z for z, a in zs if a == 1][0]:+.2f}, at a = 28: {[z for z, a in zs if a == 28][0]:+.2f}; largest: " + ", ".join(f"a={a}: {z:+.2f}" for z, a in zs[:4]))
        # null: shuffle the second rune among the pairs
        nulmax = []
        A = np.array([w[j] for w in real for j in range(len(w) - 5)]); B = np.array([w[j + 5] for w in real for j in range(len(w) - 5)])
        for t in range(200):
            dn = (A - rng.permutation(B)) % N; best = -9
            for a in range(1, N):
                Da = np.zeros(28)
                for d in range(1, N):
                    Da[(a * d) % N - 1] = D[d - 1]
                best = max(best, zfilter(dn, Da))
            nulmax.append(best)
        print(f"   null (second runes shuffled): largest of the 28: {np.mean(nulmax):+.2f} +- {np.std(nulmax):.2f}")
        for f in (1.0, 0.5, 0.3):
            zz = []
            for t in range(40):
                a0 = int(rng.integers(50000, len(eng) - 2896)); out = []
                for p in eng[a0:a0 + 2896]:
                    if rng.random() < f:
                        kk = rng.integers(0, N, 5); out.append([(x + int(kk[j % 5])) % N for j, x in enumerate(p)])
                    else:
                        out.append([(x + int(rng.integers(0, N))) % N for x in p])
                dd = diffs(out); zz.append((zfilter(dd, D), (dd == 0).mean()))
            zz = np.array(zz)
            print(f"   planted, share {f} of the words keep the five-cycle: z {zz[:, 0].mean():+.2f} (range {zz[:, 0].min():+.2f} to {zz[:, 0].max():+.2f}); equal pairs {100 * zz[:, 1].mean():.2f} %")
