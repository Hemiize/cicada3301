"""A multiply-and-shift alphabet whose MULTIPLIER is fixed inside a word: c_j = a_w p_j + b_(w, j mod 5).
Runes five apart share the shift, so c_j - c_(j+5) = a_w (p_j - p_(j+5)).  The unknown a_w makes the
differences themselves flat (as observed), but the RATIO of two such differences in the same word is the
ratio of the two plaintext differences, whatever a_w is.  Test: chi-square of that ratio (28 values) over all
pairs of five-apart slots in one word, both differences non-zero; and the log-likelihood under the English
ratio table.  Controls: English enciphered that way, and the real pairs with words shuffled internally."""
import sys, os, re, time
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from solved import S
from words2 import word_spans2, rune_spell
N = 29
INV = np.array([0] + [pow(x, N - 2, N) for x in range(1, N)])
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def ratios(words):
    out = []
    for w in words:
        L = len(w)
        if L < 7:
            continue
        d = [(w[j] - w[j + 5]) % N for j in range(L - 5)]
        for i in range(len(d)):
            for j in range(i + 1, len(d)):
                if d[i] and d[j]:
                    out.append(d[i] * INV[d[j]] % N)
    return np.array(out, dtype=np.int64)


def chi(r):
    h = np.bincount(r, minlength=N)[1:].astype(float); ex = h.sum() / 28
    return ((h - ex) ** 2 / ex).sum()


if __name__ == "__main__":
    rng = np.random.default_rng(41)
    real = []
    for k in range(7, 16):
        r = lp.idx(S[k]); real += [r[a:b] for a, b in word_spans2(S[k])]
    raw = open(os.path.join(ROOT, "data", "texts", "emerson_essays1.txt"), encoding="utf-8", errors="ignore").read()
    raw = raw[raw.find("*** START"):raw.find("*** END")].upper(); words = re.findall(r"[A-Z]+", raw)[30:]
    eng = []
    for w in words:
        try:
            eng.append(rune_spell(w))
        except Exception:
            pass
    R = np.bincount(ratios(eng[:60000]), minlength=N)[1:] + 1.0; R = R / R.sum(); LR = np.log(28 * R)
    print("English ratio table (x 28):", " ".join(f"{v * 28:.2f}" for v in R))
    rr = ratios(real)
    print(f"real pages: {len(rr)} ratios, chi-square {chi(rr):.1f} on 27, log-likelihood under English {LR[rr - 1].sum():+.1f}")
    nul = []
    for t in range(200):
        sh = [list(rng.permutation(w)) for w in real]; x = ratios(sh); nul.append((chi(x), LR[x - 1].sum()))
    nul = np.array(nul)
    print(f"runes shuffled inside each word, 200 texts: chi-square {nul[:, 0].mean():.1f} +- {nul[:, 0].std():.1f}, log-likelihood {nul[:, 1].mean():+.1f} +- {nul[:, 1].std():.1f}; share at or above the real: chi-square {np.mean(nul[:, 0] >= chi(rr)):.3f}, log-likelihood {np.mean(nul[:, 1] >= LR[rr - 1].sum()):.3f}")
    pl = []
    for t in range(40):
        a0 = int(rng.integers(60000, len(eng) - 2896)); out = []
        for p in eng[a0:a0 + 2896]:
            a = int(rng.integers(1, N)); b = rng.integers(0, N, 5)
            out.append([(a * x + int(b[j % 5])) % N for j, x in enumerate(p)])
        x = ratios(out); pl.append((chi(x), LR[x - 1].sum()))
    pl = np.array(pl)
    print(f"planted (multiplier per word, shift per place mod 5), 40 texts: chi-square {pl[:, 0].mean():.1f} (range {pl[:, 0].min():.1f}-{pl[:, 0].max():.1f}), log-likelihood {pl[:, 1].mean():+.1f} (range {pl[:, 1].min():+.1f} to {pl[:, 1].max():+.1f})")
