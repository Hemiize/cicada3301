"""Key = any function of TWO or THREE earlier cipher runes (any tableau).
Class = the runes at offsets (-a, -b) or (-a, -b, -d) before the rune (stream inside the section, or only inside the word).
Runes that share the class share an alphabet -> coincidences inside classes at the English rate.
z of the coincidences over all pairs inside classes against 1/29; classes that contain the rune just before are also
shown against 1/28 (the missing doubles).  Nulls: words of equal length swapped inside each section."""
import sys, os, time, itertools
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
import cumsum_key as CK
from fingerprint import prose_corpus
N = 29


def zc(cls, c, p0):
    u, inv = np.unique(cls, return_inverse=True); nc = len(u)
    key = inv.astype(np.int64) * N + c
    t = np.bincount(key, minlength=nc * N).reshape(nc, N).astype(float); n = t.sum(1)
    pairs = (n * (n - 1) / 2).sum(); co = (t * (t - 1) / 2).sum()
    if pairs < 200:
        return 0.0
    return (co - pairs * p0) / np.sqrt(pairs * p0 * (1 - p0))


def scan(Ly, c, label, t0, show=6):
    n = len(c); sec = Ly["sec"]; w = Ly["w"]; res = []
    pats = list(itertools.combinations(range(1, 16), 2)) + list(itertools.combinations(range(1, 9), 3))
    for pat in pats:
        m = max(pat); i = np.arange(m, n)
        for scope, g in (("section", sec), ("word", w)):
            ok = g[i] == g[i - m]
            ii = i[ok]
            if len(ii) < 300:
                continue
            cls = np.zeros(len(ii), dtype=np.int64)
            for a in pat:
                cls = cls * N + c[ii - a]
            p0 = 1 / 28 if 1 in pat else 1 / N
            res.append((zc(cls, c[ii], p0), f"runes {', '.join(str(a) for a in pat)} before, inside the {scope}"))
    z = np.array([r[0] for r in res]); res.sort(reverse=True)
    print(f"{label}: {len(res)} tests, mean z {z.mean():+.2f}, sd {z.std():.2f}; largest: " + "; ".join(f"{nm}: z {a:+.1f}" for a, nm in res[:show]) + f"  [{time.time() - t0:.0f}s]", flush=True)
    return z.max()


def swap_words(Ly, c, rng):
    w = Ly["w"]; sec = Ly["sec"]
    starts = np.r_[0, np.flatnonzero(np.diff(w)) + 1]; lens = np.diff(np.r_[starts, len(c)]); wsec = sec[starts]; cs = c.copy()
    for s in np.unique(wsec):
        for L in np.unique(lens[wsec == s]):
            ids = np.flatnonzero((wsec == s) & (lens == L)); perm = rng.permutation(ids)
            for a, b in zip(ids, perm):
                cs[starts[a]:starts[a] + L] = c[starts[b]:starts[b] + L]
    return cs


if __name__ == "__main__":
    t0 = time.time(); rng = np.random.default_rng(77)
    Ly = CK.layout(); c = Ly["c"]; n = len(c)
    eng = np.array(prose_corpus("runes", "train")[:n], dtype=np.int64)
    # planted: key = G(c[i-2], c[i-5]) with random G, random tableau
    for pa, pb in ((2, 5), (1, 3)):
        G = rng.integers(0, N, (N, N)); T = np.array([rng.permutation(N) for _ in range(N)]); out = rng.integers(0, N, n)
        for i in range(pb, n):
            out[i] = T[G[out[i - pa], out[i - pb]], eng[i]]
        scan(Ly, out, f"planted (key = G(rune {pa} before, rune {pb} before), any G, any tableau)", t0, show=3)
    G3 = rng.integers(0, N, (N, N, N)); out = rng.integers(0, N, n)
    for i in range(4, n):
        out[i] = T[G3[out[i - 1], out[i - 2], out[i - 4]], eng[i]]
    scan(Ly, out, "planted (key = G(runes 1, 2, 4 before))", t0, show=3)
    nm = [scan(Ly, swap_words(Ly, c, rng), f"null {r} (words of equal length swapped)", t0, show=2) for r in range(6)]
    print(f"null largest z: {np.mean(nm):.1f} +- {np.std(nm):.1f}")
    scan(Ly, c, "sections 7-15", t0, show=10)
