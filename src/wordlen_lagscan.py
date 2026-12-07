"""If the words were transposed (route / columnar transposition of whole words), the natural
neighbour correlation of English word lengths (about -0.14) is not at lag 1 but at some other lag
(the column height) or spread over a few lags.  Scan the word-length autocorrelation at every lag,
per section, per page and pooled; compare the most negative z with shuffled word orders.
Also the histogram against Emerson in letter spelling, and a control: Emerson words in a columnar
transposition."""
import sys, os, re
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from solved import S
from words2 import word_spans2, rune_spell, plain_spell
rng = np.random.default_rng(8)
UN = list(range(7, 16))


def lens(k):
    return np.array([b - a for a, b in word_spans2(S[k])], float)


def acf(x, maxlag):
    x = x - x.mean(); v = (x * x).mean(); n = len(x)
    return np.array([(x[:-L] * x[L:]).mean() / v * np.sqrt(n - L) for L in range(1, maxlag + 1)])   # z scores


def scan(name, x, sims=300):
    n = len(x); ml = min(n // 2, 600)
    if ml < 5:
        return
    z = acf(x, ml); best = int(np.argmin(z)) + 1; hi = int(np.argmax(z)) + 1
    mins = []; maxs = []
    for _ in range(sims):
        zz = acf(rng.permutation(x), ml); mins.append(zz.min()); maxs.append(zz.max())
    p_lo = (np.array(mins) <= z.min()).mean(); p_hi = (np.array(maxs) >= z.max()).mean()
    print(f"   {name:22s} {n:5d} words, lags 1-{ml}: most negative z {z.min():+.2f} at lag {best} (P {p_lo:.2f}); most positive {z.max():+.2f} at lag {hi} (P {p_hi:.2f}); lag 1: {z[0]:+.2f}")
    return z


def emerson(spell):
    here = os.path.dirname(os.path.abspath(__file__))
    raw = open(os.path.join(here, "..", "data", "texts", "emerson_essays1.txt"), encoding="utf-8", errors="replace").read()
    out = []
    for w in re.findall(r"[A-Za-z]+", raw):
        try:
            out.append(len(spell(w.upper())))
        except Exception:
            pass
    return np.array(out, float)


if __name__ == "__main__":
    el = emerson(plain_spell); er = emerson(rune_spell)
    allu = np.concatenate([lens(k) for k in UN])

    def hist(a, top=13):
        return np.bincount(np.minimum(a, top).astype(int), minlength=top + 1)[1:]

    def chi(h, ref):
        e = ref / ref.sum() * h.sum(); return float(((h - e) ** 2 / e).sum())
    hu = hist(allu)
    print("0. histogram of the unsolved word lengths against Emerson: letter spelling chi-square %.0f on 12 (mean %.2f), rune spelling %.0f on 12 (mean %.2f); unsolved mean %.2f" % (chi(hu, hist(el)), el.mean(), chi(hu, hist(er)), er.mean(), allu.mean()))
    print("   per cent 1..12, 13+: unsolved " + " ".join(f"{100 * v / hu.sum():4.1f}" for v in hu))
    print("                        letters  " + " ".join(f"{100 * v / len(el):4.1f}" for v in hist(el)))
    # spread of that chi-square for English samples of 2,896 words
    cs = [chi(hist(el[i:i + 2896]), hist(el)) for i in range(0, len(el) - 2896, 2896)]
    print(f"   Emerson samples of 2,896 words against the whole book (letter spelling): chi-square mean {np.mean(cs):.0f}, largest {max(cs):.0f}")
    print("1. autocorrelation scan (z per lag; P = share of shuffled orders with an extreme at least as large)")
    scan("all sections in a row", allu, 100)
    for k in UN:
        scan(f"section {k}", lens(k))
    print("2. control: Emerson, 1,729 words, natural and in a columnar word transposition (11 columns, keyed)")
    x = el[5000:5000 + 1729]
    scan("natural", x, 100)
    n = 11; R = int(np.ceil(len(x) / n)); order = rng.permutation(n)
    cols = [x[j::n] for j in order]; y = np.concatenate(cols)
    z = scan("11 keyed columns", y, 100)
    print(f"      column height {R}; z at lags {R - 1}, {R}, {R + 1}: " + " ".join(f"{z[L - 1]:+.2f}" for L in (R - 1, R, R + 1)) + f"; at 2 x height: {z[2 * R - 1]:+.2f}")
    print("3. the same scan on the count of words between stops and on lines: words per printed line (lag structure)")
