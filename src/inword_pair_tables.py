"""Are the alphabets at different places of a word related by ONE fixed permutation?
Model: c_j = P^j( A_w(p_j) ) with a fresh alphabet A_w per word and a fixed permutation P (P^5 = identity gives
the five-apart echo).  Then equal plaintext letters d places apart give c_(j+d) = P^d(c_j): the pair table of
(c_j, c_(j+d)) inside words piles up on the graph of one permutation, at the English repeat rate
(d3 5.5 %, d4 5.6 %, d2 3.5 %, d1 2.6 % against 3.45 % by chance).
Statistics per distance d = 1..6, pairs inside one word:
  chi-square of the 29 x 29 table (for d = 1 without the diagonal), and
  the heaviest permutation: the largest total count on the graph of any permutation (assignment problem).
Null: runes shuffled inside each word (d >= 2) / the whole section shuffled (d = 1, diagonal dropped).
Planted: English, fresh random alphabet per word, a fixed P of five-cycles."""
import sys, os, re
import numpy as np
from scipy.optimize import linear_sum_assignment
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from solved import S
from words2 import word_spans2, rune_spell
N = 29


def table(words, d):
    t = np.zeros((N, N))
    for w in words:
        for j in range(len(w) - d):
            t[w[j], w[j + d]] += 1
    return t


def stats(words, d):
    t = table(words, d)
    if d == 1:
        np.fill_diagonal(t, 0)
    n = t.sum(); ex = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / n
    m = ex > 0; chi = ((t - ex)[m] ** 2 / ex[m]).sum()
    r, c = linear_sum_assignment(-t); heavy = t[r, c].sum()
    return chi, heavy, n


if __name__ == "__main__":
    rng = np.random.default_rng(29)
    real = []
    for k in range(7, 16):
        r = lp.idx(S[k]); real += [list(r[a:b]) for a, b in word_spans2(S[k])]
    raw = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "texts", "emerson_essays1.txt"), encoding="utf-8", errors="ignore").read()
    raw = raw[raw.find("*** START"):raw.find("*** END")].upper(); words = re.findall(r"[A-Z]+", raw)[30:]
    eng = []
    for w in words:
        try:
            eng.append(rune_spell(w))
        except Exception:
            pass
    perm = rng.permutation(N); P = np.arange(N)
    for a in range(5):
        cyc = perm[5 * a:5 * a + 5]
        for i in range(5):
            P[cyc[i]] = cyc[(i + 1) % 5]
    PW = [np.arange(N)]
    for i in range(1, 12):
        PW.append(P[PW[-1]])
    for d in range(1, 7):
        chi, heavy, n = stats(real, d)
        nul = []
        for t in range(60):
            sh = [list(rng.permutation(w)) for w in real]; nul.append(stats(sh, d)[:2])
        nul = np.array(nul)
        pl = []
        for t in range(20):
            a0 = int(rng.integers(0, len(eng) - 2896)); out = []
            for p in eng[a0:a0 + 2896]:
                A = rng.permutation(N); out.append([int(PW[j % 5][A[x]]) for j, x in enumerate(p)])
            pl.append(stats(out, d)[:2])
        pl = np.array(pl)
        print(f"d{d}: {int(n)} pairs; chi-square {chi:.0f} (shuffled inside words {nul[:, 0].mean():.0f} +- {nul[:, 0].std():.0f}; planted {pl[:, 0].mean():.0f}); heaviest permutation {heavy:.0f} (shuffled {nul[:, 1].mean():.0f} +- {nul[:, 1].std():.1f}; planted {pl[:, 1].mean():.0f}, range {pl[:, 1].min():.0f}-{pl[:, 1].max():.0f})", flush=True)
