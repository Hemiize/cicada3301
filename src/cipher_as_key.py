"""Is the key an EARLIER CIPHER RUNE, with any tableau?   c_i = T[c_g(i)][p_i]
Then the 29 x 29 table of (key rune, cipher rune) is far from independent (each row is English under one
substitution): chi-square on 784 with z in the hundreds.  Earlier depth tests only counted equal runes
(the diagonal), which a scrambled tableau does not show.
  1. rune lag d = 1..8000 in the joined text and inside each section
  2. the rune at place j' of the word m words before (m = 1..300, j = j' ; m = 1..8, all j mod 5, j' mod 5)
  3. the block of five runes ending o runes before the word start, read forward or backward, o = 0..60,
     used in turn (place mod 5)
Planted: English, random tableau, key = cipher rune 37 before / same place of the word 3 before /
the five runes before the word."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import word5_key as W5
from fingerprint import prose_corpus
N = 29; DF = 784


def chi_z(k, c, drop_diag=False):
    if drop_diag:
        m = k != c; k = k[m]; c = c[m]
    t = np.bincount(k * N + c, minlength=N * N).reshape(N, N).astype(float)
    ex = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / t.sum()
    if drop_diag:
        ex = ex * (1 - np.eye(N)); ex *= t.sum() / ex.sum()
    mm = ex > 0; x = ((t - ex)[mm] ** 2 / ex[mm]).sum(); df = DF - (N if drop_diag else 0)
    return (x - df) / np.sqrt(2 * df)


def run(Ly, c, label, quick=False):
    n = len(c); sec = Ly["sec"]; wb = Ly["wb"]; j = Ly["j"]
    res = []
    for d in range(1, 8001 if not quick else 200):
        res.append((chi_z(c[:-d], c[d:], d == 1), f"rune lag {d}, joined text"))
        m = sec[:-d] == sec[d:]
        if m.sum() > 3000 and not quick:
            res.append((chi_z(c[:-d][m], c[d:][m], d == 1), f"rune lag {d}, inside sections"))
    # word-based
    nw = int(wb.max()) + 1; start = np.zeros(nw + 1, dtype=np.int64); Lw = np.bincount(wb, minlength=nw); start[1:] = np.cumsum(Lw)
    for m_ in range(1, 301 if not quick else 12):
        ok = (wb >= m_); src = np.zeros(n, dtype=np.int64)
        pw = wb - m_; jj = j % 5
        ok &= (jj < Lw[np.maximum(pw, 0)]); src = start[np.maximum(pw, 0)] + jj
        res.append((chi_z(c[src[ok]], c[ok]), f"same place (mod 5) of the word {m_} before"))
        if m_ <= 8:
            for a in range(5):
                for b in range(5):
                    if a == b:
                        continue
                    ok2 = (wb >= m_) & (jj == a) & (b < Lw[np.maximum(pw, 0)])
                    if ok2.sum() > 600:
                        res.append((chi_z(c[(start[np.maximum(pw, 0)] + b)[ok2]], c[ok2]), f"place {b} of the word {m_} before -> place {a}"))
    a_w = start[wb]
    for o in range(0, 61 if not quick else 8):
        for nm, src in (("forward", a_w - o - 5 + j % 5), ("backward", a_w - o - 1 - j % 5)):
            ok = src >= 0
            res.append((chi_z(c[src[ok]], c[ok], False), f"five runes ending {o} before the word, {nm}"))
    z = np.array([r[0] for r in res]); res.sort(reverse=True)
    print(f"{label}: {len(res)} tests, mean z {z.mean():+.2f}, sd {z.std():.2f}; largest: " + "; ".join(f"{nm}: z {a:+.1f}" for a, nm in res[:5]), flush=True)


if __name__ == "__main__":
    rng = np.random.default_rng(21)
    Ly = W5.layout(); c = Ly["c"]; n = len(c)
    run(Ly, c, "sections 7-15")
    cs = c.copy()
    for s in np.unique(Ly["sec"]):
        m = Ly["sec"] == s; cs[m] = rng.permutation(cs[m])
    run(Ly, cs, "null (runes shuffled inside each section)")
    eng = np.array(prose_corpus("runes", "train")[:n], dtype=np.int64); T = np.array([rng.permutation(N) for _ in range(N)])
    wb = Ly["wb"]; j = Ly["j"]; nw = int(wb.max()) + 1; Lw = np.bincount(wb, minlength=nw); start = np.zeros(nw + 1, dtype=np.int64); start[1:] = np.cumsum(Lw)
    out = np.zeros(n, dtype=np.int64)
    for i in range(n):
        out[i] = T[out[i - 37] if i >= 37 else int(rng.integers(0, N)), eng[i]]
    run(Ly, out, "planted (key = cipher rune 37 before)", quick=True)
    out = np.zeros(n, dtype=np.int64)
    for i in range(n):
        pw = wb[i] - 3; jj = j[i] % 5
        k = out[start[pw] + jj] if pw >= 0 and jj < Lw[pw] else int(rng.integers(0, N))
        out[i] = T[k, eng[i]]
    run(Ly, out, "planted (key = same place of the word 3 before)", quick=True)
    out = np.zeros(n, dtype=np.int64)
    for i in range(n):
        src = start[wb[i]] - 5 + j[i] % 5
        out[i] = T[out[src] if src >= 0 else int(rng.integers(0, N)), eng[i]]
    run(Ly, out, "planted (key = the five runes before the word, in turn)", quick=True)
