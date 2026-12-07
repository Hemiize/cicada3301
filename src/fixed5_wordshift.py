"""Five FIXED alphabets used in turn inside a word, plus one fresh shift per word:
    c_j = A_(j mod 5)(p_j) + s_w.
The word shift makes every rune count and every pair table flat, and runes five apart echo only when the
plaintext repeats.  But differences INSIDE a word do not see the shift: c_j - c_j' = A(p_j) - A'(p_j'),
a fixed function of the plaintext pair, so for fixed places their distribution is far from flat.
Test: chi-square of the difference (zero dropped: the missing doubles) for every pair of places j < j' <= 7
inside one word.  Controls: runes shuffled inside the words keeps nothing; so the null is a per-word random
shift added to... (that changes nothing) -> null = differences between runes of DIFFERENT words at the same
places; planted = English with five random alphabets and a random shift per word."""
import sys, os, re
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from solved import S
from words2 import word_spans2, rune_spell
N = 29


def chis(words, rng=None):
    out = {}
    for j in range(0, 7):
        for k in range(j + 1, 8):
            ws = [w for w in words if len(w) > k]
            if len(ws) < 150:
                continue
            a = np.array([w[j] for w in ws]); b = np.array([w[k] for w in ws])
            if rng is not None:
                b = rng.permutation(b)
            d = (b - a) % N; d = d[d != 0]
            h = np.bincount(d, minlength=N)[1:].astype(float); ex = h.sum() / 28
            out[(j, k)] = (((h - ex) ** 2 / ex).sum(), len(d))
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(8)
    real = []
    for s in range(7, 16):
        r = lp.idx(S[s]); real += [list(r[a:b]) for a, b in word_spans2(S[s])]
    R = chis(real)
    tot = sum(v[0] for v in R.values()); df = 27 * len(R)
    print(f"real pages: {len(R)} place pairs, total chi-square {tot:.0f} on {df} (z {(tot - df) / np.sqrt(2 * df):+.1f}); largest: " + "; ".join(f"{k}: {v[0]:.0f} ({v[1]} pairs)" for k, v in sorted(R.items(), key=lambda t: -t[1][0])[:5]))
    nul = [sum(v[0] for v in chis(real, rng).values()) for _ in range(100)]
    print(f"null (second rune taken from other words): total {np.mean(nul):.0f} +- {np.std(nul):.0f}")
    raw = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "texts", "emerson_essays1.txt"), encoding="utf-8", errors="ignore").read()
    raw = raw[raw.find("*** START"):raw.find("*** END")].upper(); words = re.findall(r"[A-Z]+", raw)[30:]
    eng = []
    for w in words:
        try:
            eng.append(rune_spell(w))
        except Exception:
            pass
    for nm, nalph in (("five fixed alphabets + shift per word", 5), ("one fixed alphabet + shift per word", 1)):
        pl = []
        for t in range(10):
            A = [rng.permutation(N) for _ in range(nalph)]; a0 = int(rng.integers(0, len(eng) - 2896)); out = []
            for p in eng[a0:a0 + 2896]:
                s = int(rng.integers(0, N)); out.append([(int(A[j % nalph][x]) + s) % N for j, x in enumerate(p)])
            P = chis(out); pl.append(sum(v[0] for v in P.values()) / (27 * len(P)))
        print(f"planted ({nm}), 10 texts: total chi-square / df = {np.mean(pl):.1f} (range {np.min(pl):.1f}-{np.max(pl):.1f}); real pages: {tot / df:.2f}")
