"""In-word cipher families decided without a key search.  For each family there is a transform that
removes the unknown per-word key; the transformed cipher word must then equal the transformed plaintext
word.  Count dictionary matches per word against chance (dictionary size / 29^components), and against
planted controls (English words enciphered that way, half of the words).
Families (key per word unknown, any value):
  A  one shift per word                       c[j] = p[j] + k            (and k - p[j])
  B  progressive shift                        c[j] = p[j] + k + s*j
  C1 plaintext autokey inside the word        c[j] = p[j] + p[j-1] + t   (also -, lag 2)
  D1 ciphertext autokey inside the word       c[j] = p[j] + c[j-1] + t   (also -, lag 2)
  F  word reversed + one shift
  G  runes of the word in any order + one shift
  H  affine per word                          c[j] = a*p[j] + b
  Q  quadratic shift                          c[j] = p[j] + k + s*j + u*j*j
Output: inword_families.txt"""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
from lag_signature import build_dictionary, L, first, nw, c0, N, ROOT
from words2 import rune_spell, text_words

POW = N ** np.arange(16, dtype=np.int64)
INV = np.array([0] + [pow(a, -1, N) for a in range(1, N)])


def code(a):
    a = np.asarray(a) % N
    return (a.astype(np.int64) * POW[:a.shape[-1]]).sum(-1)


def d1(a): return a[..., 1:] - a[..., :-1]
def d2(a): return d1(d1(a))
def d3(a): return d1(d2(a))


def canon_multiset(a):
    a = np.atleast_2d(a) % N; best = None
    for s in range(N):
        v = code(np.sort((a + s) % N, axis=-1))
        best = v if best is None else np.minimum(best, v)
    return best


def affine_sig(a):
    a = np.atleast_2d(a) % N
    den = (a[:, 1] - a[:, 0]) % N
    r = ((a[:, 2:] - a[:, :1]) * INV[den][:, None]) % N
    out = code(r); out[den == 0] = -1 - np.arange((den == 0).sum())      # undefined: never match
    return out


# name, plaintext transform, cipher transform, number of components as a function of L, minimum L
FAM = [
    ("A  one shift per word, c = p + k", lambda W: code(d1(W)), lambda X: code(d1(X)), lambda l: l - 1, 4),
    ("A' one shift per word, c = k - p", lambda W: code(-d1(W)), lambda X: code(d1(X)), lambda l: l - 1, 4),
    ("B  progressive shift, c = p + k + s*j", lambda W: code(d2(W)), lambda X: code(d2(X)), lambda l: l - 2, 5),
    ("B' progressive, c = k + s*j - p", lambda W: code(-d2(W)), lambda X: code(d2(X)), lambda l: l - 2, 5),
    ("Q  quadratic shift, c = p + k + s*j + u*j*j", lambda W: code(d3(W)), lambda X: code(d3(X)), lambda l: l - 3, 6),
    ("C1 plaintext autokey, c[j] = p[j] + p[j-1] + t", lambda W: code(d1(W[..., 1:] + W[..., :-1])), lambda X: code(d1(X[..., 1:])), lambda l: l - 2, 5),
    ("C2 plaintext autokey, c[j] = p[j] - p[j-1] + t", lambda W: code(d1(W[..., 1:] - W[..., :-1])), lambda X: code(d1(X[..., 1:])), lambda l: l - 2, 5),
    ("C3 plaintext autokey, c[j] = p[j-1] - p[j] + t", lambda W: code(-d1(W[..., 1:] - W[..., :-1])), lambda X: code(d1(X[..., 1:])), lambda l: l - 2, 5),
    ("C4 plaintext autokey lag 2, c[j] = p[j] + p[j-2] + t", lambda W: code(d1(W[..., 2:] + W[..., :-2])), lambda X: code(d1(X[..., 2:])), lambda l: l - 3, 6),
    ("C5 plaintext autokey lag 2, c[j] = p[j] - p[j-2] + t", lambda W: code(d1(W[..., 2:] - W[..., :-2])), lambda X: code(d1(X[..., 2:])), lambda l: l - 3, 6),
    ("D1 ciphertext autokey, c[j] = p[j] + c[j-1] + t", lambda W: code(d1(W[..., 1:])), lambda X: code(d1(X[..., 1:] - X[..., :-1])), lambda l: l - 2, 5),
    ("D2 ciphertext autokey, c[j] = p[j] - c[j-1] + t", lambda W: code(d1(W[..., 1:])), lambda X: code(d1(X[..., 1:] + X[..., :-1])), lambda l: l - 2, 5),
    ("D3 ciphertext autokey, c[j] = c[j-1] - p[j] + t", lambda W: code(-d1(W[..., 1:])), lambda X: code(d1(X[..., 1:] - X[..., :-1])), lambda l: l - 2, 5),
    ("D4 ciphertext autokey lag 2, c[j] = p[j] + c[j-2] + t", lambda W: code(d1(W[..., 2:])), lambda X: code(d1(X[..., 2:] - X[..., :-2])), lambda l: l - 3, 6),
    ("D5 ciphertext autokey lag 2, c[j] = c[j-2] - p[j] + t", lambda W: code(-d1(W[..., 2:])), lambda X: code(d1(X[..., 2:] - X[..., :-2])), lambda l: l - 3, 6),
    ("F  word reversed + one shift", lambda W: code(d1(W[..., ::-1])), lambda X: code(d1(X)), lambda l: l - 1, 4),
    ("G  runes in any order + one shift", canon_multiset, canon_multiset, None, 7),
    ("H  affine per word, c = a*p + b", affine_sig, affine_sig, lambda l: l - 2, 5),
]


def run(c, D, Pr, tag, names=None, show=0, only=None):
    Pr(f"\n== {tag}")
    res = {}
    for name, fW, fX, comps, lmin in FAM:
        if only and not name.startswith(only):
            continue
        words = hits = 0; exp = 0.0; shown = []
        for l in range(lmin, 15):
            if l not in D:
                continue
            dc = fW(D[l]); u = np.unique(dc[dc >= 0]); ds = np.sort(dc)
            fr = len(u) / N ** comps(l) if comps else None
            if comps and len(D[l]) / N ** comps(l) > 0.5:
                continue
            idx = np.where(L == l)[0]
            if not len(idx):
                continue
            X = np.stack([c[first[t]:first[t] + l] for t in idx]); cx = fX(X)
            h = np.searchsorted(ds, cx, "right") - np.searchsorted(ds, cx, "left")
            words += len(idx); hits += int((h > 0).sum()); exp += len(idx) * (fr if fr is not None else np.nan)
            if show and names is not None:
                order = np.argsort(dc)
                for q in np.where(h > 0)[0]:
                    if l >= lmin + 2:
                        wd = D[l][order[np.searchsorted(ds, cx[q], "left")]]
                        shown.append((l, int(idx[q]), "-".join(lp.LAT[v] for v in X[q]), names.get(tuple(int(v) for v in wd), "?")))
        res[name] = (words, hits, exp)
        Pr(f"   {name:56s}: {words:5d} words tested, {hits:4d} with a dictionary match (chance {exp:.1f})" if exp == exp else f"   {name:56s}: {words:5d} words tested, {hits:4d} with a dictionary match")
        for s in sorted(shown, key=lambda s: -s[0])[:show]:
            Pr(f"         word {s[1]} ({s[0]} runes) {s[2]} ~ {s[3]}")
    return res


if __name__ == "__main__":
    out = open(os.path.join(ROOT, "inword_families.txt"), "w", encoding="utf-8")

    def Pr(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); out.write(s + "\n"); out.flush()

    D, names = build_dictionary()
    run(c0, D, Pr, "the text (sections 7-15)", names, show=3)
    rng = np.random.default_rng(12)
    run(rng.permutation(c0), D, Pr, "runes shuffled")
    toks = []
    for wd in text_words(os.path.join(ROOT, "data/texts/emerson_essays1.txt")):
        try:
            r = rune_spell(wd)
        except Exception:
            continue
        if len(r):
            toks.append(np.asarray(r, dtype=int))
    by = {}
    for t in toks:
        by.setdefault(len(t), []).append(t)

    def plant(fn):
        x = c0.copy()
        for t in range(0, nw, 2):                       # every second word
            l = int(L[t])
            if l in by:
                x[first[t]:first[t] + l] = fn(by[l][rng.integers(len(by[l]))], l) % N
        return x

    def autokey_p(p, l):
        y = p.copy(); y[1:] = p[1:] + p[:-1] + rng.integers(N); y[0] = rng.integers(N); return y

    def autokey_c(p, l):
        y = np.zeros(l, int); y[0] = rng.integers(N); t = rng.integers(N)
        for j in range(1, l):
            y[j] = (p[j] + y[j - 1] + t) % N
        return y

    plants = [("A ", lambda p, l: p + rng.integers(N)), ("B ", lambda p, l: p + rng.integers(N) + rng.integers(N) * np.arange(l)),
              ("Q ", lambda p, l: p + rng.integers(N) + rng.integers(N) * np.arange(l) + rng.integers(N) * np.arange(l) ** 2),
              ("C1", autokey_p), ("D1", autokey_c), ("F ", lambda p, l: p[::-1] + rng.integers(N)),
              ("G ", lambda p, l: rng.permutation(p) + rng.integers(N)), ("H ", lambda p, l: p * rng.integers(1, N) + rng.integers(N))]
    Pr("\ncontrols: every second word is an English word enciphered by the family named")
    for key, fn in plants:
        run(plant(fn), D, Pr, f"control for family {key.strip()}", only=key)
