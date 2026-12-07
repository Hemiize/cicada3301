"""ONE unknown number per word, everything else fixed:  c_j = T_j[s_w][p_j]  with any fixed tableaux T_j
(one per place, or one for all) and one key value s_w per word (29 values).
Then the table of (c_j, c_j') for fixed places j, j' is a mixture of 29 scrambled English pair tables and
stays far from flat (English pairs at fixed places of a word are very uneven).
Test: chi-square of the 29 x 29 table for every pair of places j < j' <= 6, pairs of equal runes dropped
(the missing doubles), against the same with the second rune taken from other words.
Planted: English, random tableaux, one random key value per word."""
import sys, os, re
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from solved import S
from words2 import word_spans2, rune_spell
N = 29


def chi_tab(a, b):
    m = a != b; a = a[m]; b = b[m]
    t = np.bincount(a * N + b, minlength=N * N).reshape(N, N).astype(float)
    ex = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / t.sum(); ex = ex * (1 - np.eye(N)); ex *= t.sum() / ex.sum()
    mm = ex > 0
    return ((t - ex)[mm] ** 2 / ex[mm]).sum()


def total(words, rng=None):
    tot = 0; per = {}
    for j in range(0, 6):
        for k in range(j + 1, 7):
            ws = [w for w in words if len(w) > k]
            if len(ws) < 300:
                continue
            a = np.array([w[j] for w in ws]); b = np.array([w[k] for w in ws])
            if rng is not None:
                b = rng.permutation(b)
            x = chi_tab(a, b); per[(j, k)] = (x, len(ws)); tot += x
    return tot, per


if __name__ == "__main__":
    rng = np.random.default_rng(12)
    real = []
    for s in range(7, 16):
        r = lp.idx(S[s]); real += [list(r[a:b]) for a, b in word_spans2(S[s])]
    tot, per = total(real)
    nul = np.array([total(real, rng)[0] for _ in range(60)])
    print(f"real pages: {len(per)} place pairs, total chi-square {tot:.0f}; second rune from other words: {nul.mean():.0f} +- {nul.std():.0f} (z {(tot - nul.mean()) / nul.std():+.1f})")
    print("   per place pair: " + "  ".join(f"{k}: {v[0]:.0f}" for k, v in per.items()))
    raw = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "texts", "emerson_essays1.txt"), encoding="utf-8", errors="ignore").read()
    raw = raw[raw.find("*** START"):raw.find("*** END")].upper(); words = re.findall(r"[A-Z]+", raw)[30:]
    eng = []
    for w in words:
        try:
            eng.append(rune_spell(w))
        except Exception:
            pass
    for nm, ntab, nkey in (("one tableau per place mod 5, key value per word", 5, 29), ("one tableau for all places, key value per word", 1, 29), ("one tableau per place mod 5, TWO key values per word (odd and even places)", 5, -2)):
        zs = []
        for t in range(6):
            T = np.array([[rng.permutation(N) for _ in range(N)] for _ in range(ntab)]); a0 = int(rng.integers(0, len(eng) - 2896)); out = []
            for p in eng[a0:a0 + 2896]:
                s = rng.integers(0, N, 2)
                out.append([int(T[j % ntab][s[j % 2] if nkey == -2 else s[0]][x]) for j, x in enumerate(p)])
            tp, _ = total(out); nn = np.array([total(out, rng)[0] for _ in range(12)]); zs.append((tp - nn.mean()) / nn.std())
        print(f"planted ({nm}), 6 texts: z {np.mean(zs):+.1f} (range {np.min(zs):+.1f} to {np.max(zs):+.1f})", flush=True)
