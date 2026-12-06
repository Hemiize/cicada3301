"""Word-aligned depth test.  If the alphabet of a rune is fixed by (number of the word in
its section, place in the word) and the key starts again in each section, then rune j of
word w is equal in two sections at the English rate (about 6 %) instead of 3.45 %.
Unlike the rune-aligned depth tests, null runes inside words do not destroy this alignment.
For every pair of sections and every word offset -60..60; places counted from the word
start and from the word end; also sections aligned by clause (sentence) number and by line.
Control: two English texts with the same word-indexed alphabets and 10 % nulls."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
from words2 import word_spans2, text_words, rune_spell
N = 29; W = 12
rng = np.random.default_rng(3)


def table(ws, mode):
    T = -np.ones((len(ws), W), dtype=np.int64)
    for i, w in enumerate(ws):
        v = w if mode == "start" else w[::-1]
        L = min(len(v), W); T[i, :L] = v[:L]
    return T


def depth(TA, TB, off):
    if off >= 0:
        a, b = TA[off:], TB
    else:
        a, b = TA, TB[-off:]
    n = min(len(a), len(b))
    if n < 30:
        return 0, 0
    a, b = a[:n], b[:n]; ok = (a >= 0) & (b >= 0)
    return int(((a == b) & ok).sum()), int(ok.sum())


def scan(tabs, label, offs=range(-60, 61)):
    keys = sorted(tabs)
    res = []; tot0 = [0, 0]
    for x in range(len(keys)):
        for y in range(x + 1, len(keys)):
            for off in offs:
                h, n = depth(tabs[keys[x]], tabs[keys[y]], off)
                if n >= 200:
                    res.append(((h - n / N) / np.sqrt(n / N * (1 - 1 / N)), keys[x], keys[y], off, h, n))
                    if off == 0:
                        tot0[0] += h; tot0[1] += n
    res.sort(reverse=True)
    zz = np.array([r[0] for r in res])
    print(f"{label}: {len(res)} alignments; offset 0 summed over all pairs: {tot0[0]}/{tot0[1]} = {100 * tot0[0] / max(tot0[1], 1):.2f} % "
          f"(z {(tot0[0] - tot0[1] / N) / np.sqrt(max(tot0[1], 1) / N):+.1f}); all z: mean {zz.mean():+.2f}, sd {zz.std():.2f}; top: " +
          "; ".join(f"z {r[0]:+.1f} sec {r[1]}/{r[2]} offset {r[3]} ({r[4]}/{r[5]})" for r in res[:4]))
    sys.stdout.flush()


secw = {}
for k in (7, 8, 9, 11, 12, 13, 14, 15):
    c = np.array(lp.idx(S[k])); secw[k] = [c[a:b] for a, b in word_spans2(S[k])]

# control
EW = [np.array(rune_spell(w)) for w in text_words(os.path.join(os.path.dirname(__file__), "..", "data", "texts", "emerson_essays1.txt"))]
EW = [w for w in EW if len(w)]
P = np.array([[rng.permutation(N) for _ in range(5)] for _ in range(700)])       # alphabets by (word number, place mod 5)
ctl = {}
for name, start in (("A", 3000), ("B", 30000), ("C", 52000)):
    out = []
    for wi, w in enumerate(EW[start:start + 400]):
        w2 = []
        for x in w:
            while rng.random() < 0.10:
                w2.append(-1)
            w2.append(x)
        w = np.array(w2); c = P[wi, np.arange(len(w)) % 5, np.where(w < 0, 0, w)]
        out.append(np.where(w < 0, rng.integers(0, N, len(w)), c))
    ctl[name] = out
scan({k: table(v, "start") for k, v in ctl.items()}, "control (3 English texts of 400 words, shared word-indexed alphabets, 10 % nulls), from word start")
scan({k: table(v, "start") for k, v in secw.items()}, "real text, words aligned, places from the word start")
scan({k: table(v, "end") for k, v in secw.items()}, "real text, words aligned, places from the word end")
