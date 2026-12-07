"""A MULTIPLIER per word and place: c + t = (p + u) * m(word, place mod 5) mod 29.
Runes five apart in a word share m, so in the logarithm domain (dlog to a primitive root, mod 28) their
difference is a plaintext difference, non-flat for English, whatever u is.  Only the offset t (which cipher
rune is the zero element) is unknown: 29 tests.  Statistic: chi-square of the 27 non-zero dlog differences
over the in-word pairs five apart (pairs with a zero element or equal runes dropped).
Also the steps instead of the runes: step = (p + u) * m, with the step taken inside the word.
Controls: runes shuffled inside the words; English planted with random multipliers."""
import sys, os, re
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from solved import S
from words2 import word_spans2, rune_spell
N = 29
DL = np.full(N, -1); x = 1
for e in range(28):
    DL[x] = e; x = x * 2 % N


def stat(words, t, steps=False):
    d = []
    for w in words:
        v = np.array(w)
        if steps:
            v = (v[1:] - v[:-1]) % N
        else:
            v = (v + t) % N
        if len(v) < 6:
            continue
        a = v[:-5]; b = v[5:]; m = (a != 0) & (b != 0) & (a != b)
        d.append((DL[a[m]] - DL[b[m]]) % 28)
    d = np.concatenate(d); h = np.bincount(d, minlength=28)[1:].astype(float); ex = h.sum() / 27
    return ((h - ex) ** 2 / ex).sum(), len(d)


if __name__ == "__main__":
    rng = np.random.default_rng(3)
    real = []
    for k in range(7, 16):
        r = lp.idx(S[k]); real += [list(r[a:b]) for a, b in word_spans2(S[k])]
    res = sorted([(stat(real, t)[0], t) for t in range(N)], reverse=True)
    print(f"real pages, runes: chi-square on 26 for the 29 zero elements: largest " + ", ".join(f"t={t}: {x:.1f}" for x, t in res[:5]) + f"; mean {np.mean([x for x, _ in res]):.1f}; pairs {stat(real, 0)[1]}")
    xs, n = stat(real, 0, True); print(f"real pages, steps inside the word: chi-square {xs:.1f} on 26 ({n} pairs)")
    nm = []; ns = []
    for i in range(100):
        sh = [list(rng.permutation(w)) for w in real]; nm.append(max(stat(sh, t)[0] for t in range(N))); ns.append(stat(sh, 0, True)[0])
    print(f"runes shuffled inside the words, 100 texts: largest of the 29: {np.mean(nm):.1f} +- {np.std(nm):.1f} (up to {np.max(nm):.1f}); steps: {np.mean(ns):.1f} +- {np.std(ns):.1f}")
    raw = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "texts", "emerson_essays1.txt"), encoding="utf-8", errors="ignore").read()
    raw = raw[raw.find("*** START"):raw.find("*** END")].upper(); words = re.findall(r"[A-Z]+", raw)[30:]
    eng = []
    for w in words:
        try:
            eng.append(rune_spell(w))
        except Exception:
            pass
    pr = []; ps = []
    for i in range(30):
        a0 = int(rng.integers(0, len(eng) - 2896)); out = []; out2 = []
        for p in eng[a0:a0 + 2896]:
            m = rng.integers(1, N, 5)
            c = [((x + 1) * int(m[j % 5]) - 7) % N for j, x in enumerate(p)]; out.append(c)
            c2 = [int(rng.integers(0, N))]
            for j, x in enumerate(p[1:]):
                c2.append((c2[-1] + (x + 1) * int(m[j % 5])) % N)
            out2.append(c2)
        r = sorted([(stat(out, t)[0], t) for t in range(N)], reverse=True); pr.append(r[0]); ps.append(stat(out2, 0, True)[0])
    print(f"planted c + 7 = (p + 1) m, 30 texts: largest chi-square {np.mean([x for x, _ in pr]):.1f} (range {min(x for x, _ in pr):.1f}-{max(x for x, _ in pr):.1f}), at t=7 in {sum(t == 7 for _, t in pr)} of 30")
    print(f"planted step = (p + 1) m, 30 texts: chi-square {np.mean(ps):.1f} (range {np.min(ps):.1f}-{np.max(ps):.1f})")
