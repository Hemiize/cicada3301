"""The book's own rune stream as the key, taken in BLOCKS per word (the five-cycle model):
   c(w, j) = T[ K[n_w + (j mod 5) + o] ][p],  K = the runes of the whole book in order (all sections, as
   printed), n_w from the index laws of word5_key.py (A1..A7 with word counts per section / sentence / book,
   B, C), every offset o that keeps the index inside the book.  Any tableau: chi-square of (key rune,
   cipher rune).  Run per target section too, so a key that restarts at each section shows.
Planted: English in the real layout, key = book runes, law A5 with words counted per book, offset 777."""
import sys, os, time
os.environ.setdefault("EXPR_NOFF", "2000")
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from solved import S
import word5_key as W5
from fingerprint import prose_corpus
N = 29


def chi_many(K, idx, c, offs):
    """z for every offset in offs (vectorised in chunks)"""
    out = np.zeros(len(offs)); n = len(c)
    for s in range(0, len(offs), 256):
        o = np.asarray(offs[s:s + 256]); kv = K[idx[None, :] + o[:, None]]           # (m, n)
        m = len(o); flat = (np.arange(m)[:, None] * (N * N) + kv * N + c[None, :]).ravel()
        t = np.bincount(flat, minlength=m * N * N).reshape(m, N, N).astype(float)
        r = t.sum(2, keepdims=True); col = t.sum(1, keepdims=True); ex = r * col / n
        with np.errstate(divide="ignore", invalid="ignore"):
            x = np.where(ex > 0, (t - ex) ** 2 / ex, 0).sum((1, 2))
        df = ((r[:, :, 0] > 0).sum(1) - 1) * (N - 1)
        out[s:s + m] = (x - df) / np.sqrt(2 * df)
    return out


def scan(K, Ly, c, label, t0, secs=None):
    SCH = W5.schemes(Ly); res = []; nt = 0
    targets = [("all", np.ones(len(c), dtype=bool))] + ([(f"section {k}", Ly["sec"] == k) for k in (secs or [])])
    for tn, m in targets:
        if m.sum() < 600:
            continue
        for sn, idx in SCH:
            ii = idx[m]; lo = -int(ii.min()); hi = len(K) - 1 - int(ii.max())
            if hi <= lo:
                continue
            offs = np.arange(lo, hi + 1); z = chi_many(K, ii, c[m], offs); nt += len(offs)
            for i in np.argsort(-z)[:3]:
                res.append((float(z[i]), tn, sn, int(offs[i])))
    res.sort(reverse=True)
    print(f"{label}: {nt} tests; largest: " + "; ".join(f"{tn} / {sn} / offset {o}: z {z:+.1f}" for z, tn, sn, o in res[:6]) + f"  [{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    t0 = time.time(); rng = np.random.default_rng(44)
    K = np.array([x for k in range(len(S)) for x in lp.idx(S[k])], dtype=np.int64)
    Ly = W5.layout(); c = Ly["c"]
    print(f"book: {len(K)} runes; unread: {len(c)}", flush=True)
    eng = np.array(prose_corpus("runes", "train")[:len(c)], dtype=np.int64); T = np.array([rng.permutation(N) for _ in range(N)])
    Kr = rng.integers(0, N, 40000)
    idx = 5 * Ly["wb"] + Ly["j"] % 5 + 777; cc = T[Kr[idx], eng]
    scan(Kr, Ly, cc, "planted (random key stream of 40,000, law A5 per book, offset 777)", t0)
    Kn = rng.permutation(K)
    scan(Kn, Ly, c, "null (book runes in random order as key)", t0, secs=range(7, 16))
    scan(K, Ly, c, "real: the book's rune stream as key", t0, secs=range(7, 16))
    # the same with the book read backwards
    scan(K[::-1].copy(), Ly, c, "real: the book's rune stream read backwards as key", t0, secs=range(7, 16))
