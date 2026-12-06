"""Per-word scrambling on top of a fixed position key.
If rune j of a word is A_w(E_j(p_j)) with E_j the same for all words (depends on the place j)
and A_w a map chosen per word, then quantities that A_w cannot change have an English-like,
non-flat histogram over all words:
  A_w = shift:          c_j - c_i
  A_w = multiplier:     c_j / c_i          (runes numbered 0..28 and 1..29)
  A_w = affine:         (c_k - c_i) / (c_j - c_i)
Measured: index of coincidence of each quantity (1.00 = flat) for the places i, j, k from the
word start and from the word end, against the same quantity built from runes of different
words (place kept).  Control: English words, Vigenere restarted at each word with a fixed key,
then a random affine map per word."""
import sys, os, itertools
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
from words2 import word_spans2, text_words, rune_spell
N = 29
rng = np.random.default_rng(4)
INV = np.array([0] + [pow(x, N - 2, N) for x in range(1, N)])


def tab(ws, mode, width=6):
    T = -np.ones((len(ws), width), dtype=np.int64)
    for i, w in enumerate(ws):
        v = w if mode == "start" else w[::-1]
        L = min(len(v), width); T[i, :L] = v[:L]
    return T


def ioc(v):
    n = len(v)
    if n < 100:
        return float("nan"), 0.0
    h = np.bincount(v, minlength=N).astype(float)
    x = (h * (h - 1)).sum() / (n * (n - 1)) * N
    return x, (x - 1) / (np.sqrt(2 * (N - 1)) / n)          # z of the IoC against flat


def quantities(T, perm=False):
    """perm: take every place from a differently shuffled word list (destroys the word, keeps the place)."""
    cols = [T[rng.permutation(len(T)), j] if perm else T[:, j] for j in range(T.shape[1])]
    out = {}
    W = T.shape[1]
    for i, j in itertools.combinations(range(W), 2):
        a, b = cols[i], cols[j]; ok = (a >= 0) & (b >= 0)
        out[("shift", i, j)] = (b[ok] - a[ok]) % N
        ok0 = ok & (a > 0) & (b > 0); out[("mult 0..28", i, j)] = b[ok0] * INV[a[ok0]] % N
        a1, b1 = (a + 1) % N, (b + 1) % N; ok1 = ok & (a1 > 0) & (b1 > 0); out[("mult 1..29", i, j)] = b1[ok1] * INV[a1[ok1]] % N
    for i, j, k in itertools.combinations(range(W), 3):
        a, b, c = cols[i], cols[j], cols[k]; ok = (a >= 0) & (b >= 0) & (c >= 0) & (a != b)
        r = (c[ok] - a[ok]) % N * INV[(b[ok] - a[ok]) % N] % N
        out[("affine", i, j, k)] = r[r != 1] if k == j + 1 else r      # ratio 1 is a double (c_k = c_j), which the text avoids
    return out


def report(ws, label, nperm=30):
    print(label)
    for mode in ("start", "end"):
        T = tab(ws, mode)
        real = {k: ioc(v) for k, v in quantities(T).items()}
        null = {}
        for _ in range(nperm):
            for k, v in quantities(T, perm=True).items():
                null.setdefault(k, []).append(ioc(v)[0])
        rows = []
        for k, (x, z) in real.items():
            nv = np.array(null[k]); nv = nv[~np.isnan(nv)]
            if len(nv) and not np.isnan(x):
                rows.append(((x - nv.mean()) / max(nv.std(), 1e-9), x, nv.mean(), k))
        rows.sort(reverse=True)
        for kind in ("shift", "mult 0..28", "mult 1..29", "affine"):
            sel = [r for r in rows if r[3][0] == kind]
            b = sel[0]
            if kind == "affine" and label.startswith("real"):
                print("     affine, all place sets: " + ", ".join(f"{r[3][1:]} {r[0]:+.1f}" for r in sel))
            print(f"  from word {mode:5s} {kind:10s}: {len(sel)} place sets; largest: places {b[3][1:]}, IoC {b[1]:.3f} (other words {b[2]:.3f}), z {b[0]:+.1f}; mean z {np.mean([r[0] for r in sel]):+.2f}")
    sys.stdout.flush()


words = []
for k in range(7, 16):
    c = np.array(lp.idx(S[k])); words += [c[a:b] for a, b in word_spans2(S[k])]
EW = [np.array(rune_spell(w)) for w in text_words(os.path.join(os.path.dirname(__file__), "..", "data", "texts", "emerson_essays1.txt"))]
EW = [w for w in EW if len(w)][20000:22896]
K = rng.integers(0, N, 40)
for nulls in (0.0, 0.10):
    ctl = []
    for w in EW:
        if nulls:
            w2 = []
            for x in w:
                while rng.random() < nulls:
                    w2.append(-1)
                w2.append(x)
            w = np.array(w2)
        e = np.where(w < 0, rng.integers(0, N, len(w)), (w + K[:len(w)]) % N)
        ctl.append((e * rng.integers(1, N) + rng.integers(0, N)) % N)
    report(ctl, f"control: English, fixed key from each word start, random affine map per word, nulls {nulls:.2f}")
report(words, "real text, sections 7-15")
