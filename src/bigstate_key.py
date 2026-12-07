"""A key state with THOUSANDS of values made from the cipher itself.
The one repeated word pair (D-J-U B-E-I) and the lack of any other repeat fit a cipher whose state has some
thousands of values.  Model: c_i = T[G(A_i)][p_i] with any G and T, where
   A_i = running total of v(c_t) over the earlier runes of the section / sentence / line / word,
         taken exactly (no reduction) or mod M for every M from 30 to 3400,
   v = rune index, index + 1 or prime value;
and per word: A_w = total of the cipher words before (in the section / sentence), exact or mod M, with the place
in the word (mod 5) as second part of the class.
Runes that share the class value share an alphabet: coincidences inside classes at the English rate.
Statistic: z of the coincidences over all pairs inside classes against 1/29."""
import sys, os, time
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
import cumsum_key as CK
from fingerprint import prose_corpus
N = 29
PR = np.array(lp.PRIME)


def zc(cls, c):
    u, inv = np.unique(cls, return_inverse=True); nc = len(u)
    t = np.bincount(inv * N + c, minlength=nc * N).reshape(nc, N).astype(float); n = t.sum(1)
    pairs = (n * (n - 1) / 2).sum(); co = (t * (t - 1) / 2).sum()
    if pairs < 500:
        return 0.0
    return (co - pairs / N) / np.sqrt(pairs / N * (1 - 1 / N))


def scan(Ly, c, label, t0, mods=range(30, 3401)):
    res = []; VAL = (("index", c), ("index + 1", c + 1), ("prime value", PR[c])); j5 = Ly["j"] % 5
    w = Ly["w"]; nw = int(w.max()) + 1; wsec = np.zeros(nw, dtype=np.int64); wsec[w] = Ly["sec"]; wcl = np.zeros(nw, dtype=np.int64); wcl[w] = Ly["cl"]
    for vn, v in VAL:
        tot = {g: CK.running(v, Ly[g]) for g in ("sec", "cl", "ln", "w")}
        for g in ("cl", "ln", "w"):
            res.append((zc(tot[g], c), f"exact total of {vn} over the earlier runes of the {g}"))
            res.append((zc(tot[g] * 5 + j5, c), f"exact total of {vn} over the earlier runes of the {g}, place mod 5"))
        ws = np.bincount(w, weights=v, minlength=nw).astype(np.int64)
        wt = {"sec": CK.running(ws, wsec)[w], "cl": CK.running(ws, wcl)[w]}
        prev = np.r_[0, ws[:-1]][w]
        res.append((zc(prev * 5 + j5, c), f"exact {vn} sum of the word before, place mod 5"))
        res.append((zc(wt["cl"] * 5 + j5, c), f"exact {vn} total of the words before in the sentence, place mod 5"))
        for M in mods:
            res.append((zc(tot["sec"] % M, c), f"total of {vn} over the earlier runes of the section mod {M}"))
            res.append((zc((wt["sec"] % M) * 5 + j5, c), f"{vn} total of the words before in the section mod {M}, place mod 5"))
            if M <= 600:
                res.append((zc(tot["cl"] % M, c), f"total of {vn} over the earlier runes of the sentence mod {M}"))
                res.append((zc((wt["cl"] % M) * 5 + j5, c), f"{vn} total of the words before in the sentence mod {M}, place mod 5"))
    z = np.array([r[0] for r in res]); res.sort(reverse=True)
    print(f"{label}: {len(res)} tests, mean z {z.mean():+.2f}, sd {z.std():.2f}; largest: " + "; ".join(f"{nm}: z {a:+.1f}" for a, nm in res[:5]) + f"  [{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    t0 = time.time(); rng = np.random.default_rng(55)
    Ly = CK.layout(); c = Ly["c"]; n = len(c)
    eng = np.array(prose_corpus("runes", "train")[:n], dtype=np.int64); T = np.array([rng.permutation(N) for _ in range(N)]); G = rng.integers(0, N, 3301)
    out = np.zeros(n, dtype=np.int64); tot = 0; last = -1
    for i in range(n):
        if Ly["sec"][i] != last:
            tot = 0; last = Ly["sec"][i]
        out[i] = T[G[tot % 3301], eng[i]]; tot += int(PR[out[i]])
    scan(Ly, out, "planted (key = G(running prime total of the section mod 3301), any G, any tableau)", t0, mods=range(3290, 3312))
    # word-level planted: five alphabets from the word total mod 1033
    T5 = np.array([[rng.permutation(N) for _ in range(5)] for _ in range(1033)]); out = np.zeros(n, dtype=np.int64); w = Ly["w"]; acc = 0; cur = 0; curw = -1; last = -1
    for i in range(n):
        if Ly["sec"][i] != last:
            acc = 0; cur = 0; last = Ly["sec"][i]; curw = w[i]
        if w[i] != curw:
            acc += cur; cur = 0; curw = w[i]
        out[i] = T5[acc % 1033, Ly["j"][i] % 5, eng[i]]; cur += int(PR[out[i]])
    scan(Ly, out, "planted (five alphabets per word from the prime total of the words before mod 1033)", t0, mods=range(1025, 1040))
    cs = c.copy()
    for s in np.unique(Ly["sec"]):
        m = Ly["sec"] == s; cs[m] = rng.permutation(cs[m])
    scan(Ly, cs, "null (runes shuffled inside each section)", t0)
    scan(Ly, c, "sections 7-15", t0)
