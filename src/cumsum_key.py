"""The key as a running total of the CIPHER itself.
Model: c_i = T[k_i][p_i] with any tableau T and k_i a total over earlier cipher runes:
  rune level:  k_i = sum of v(c_t) over a window, mod 29;  v = rune index, index + 1, prime value;
               window = everything before i in the section / sentence / line / word, or the last n runes (n = 2..12)
  word level:  one key value per word from the cipher words before it (prime sum or index sum of the word
               before, of the two before, of all before in the sentence / section; number of runes before),
               mod 29, combined with the place in the word (none / mod 5 / place)
Inside one class the cipher rune is then the plaintext letter under one substitution: IoC x 29 about 1.7.
Controls: English with k_i = sum of all earlier cipher runes of the section (random tableau), and with the
prime sum of the cipher word before as word key and five alphabets per key value."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from solved import S
from fingerprint import prose_corpus
N = 29
PR = np.array(lp.PRIME)


def layout():
    cols = {k: [] for k in ("c", "sec", "cl", "ln", "w", "j")}
    w = 0; clg = 0; lng = 0
    for k in range(7, 16):
        cur = False; j = 0
        for ch in S[k]:
            if ch in lp.RUNE_IDX:
                for nm, v in (("c", lp.RUNE_IDX[ch]), ("sec", k), ("cl", clg), ("ln", lng), ("w", w), ("j", j)):
                    cols[nm].append(v)
                j += 1; cur = True
            elif ch == "\n":
                lng += 1
            elif ch in "/%":
                continue
            else:
                if cur:
                    w += 1; j = 0; cur = False
                if ch == ".":
                    clg += 1
        if cur:
            w += 1
        clg += 1; lng += 1
    return {k: np.array(v, dtype=np.int64) for k, v in cols.items()}


def ioc_z(cls, c):
    cls = np.unique(cls, return_inverse=True)[1]; nc = int(cls.max()) + 1
    t = np.bincount(cls * N + c, minlength=nc * N).reshape(nc, N).astype(float); n = t.sum(1)
    co = (t * (t - 1)).sum(); pr = (n * (n - 1)).sum()
    return co / pr * N, (co / pr * N - 1) / np.sqrt(2 * (N - 1) / pr)


def running(v, grp):
    """sum of v over the earlier runes of the same group (group ids non-decreasing)"""
    cs = np.cumsum(v) - v; first = np.r_[True, grp[1:] != grp[:-1]]; base = np.maximum.accumulate(np.where(first, cs, 0))
    # base must be the cumsum at the group start: groups are contiguous, so take cs at first index of the group
    idx = np.maximum.accumulate(np.where(first, np.arange(len(v)), 0))
    return cs - cs[idx]


def tests(Ly, c):
    out = []
    VAL = (("index", c), ("index + 1", c + 1), ("prime value", PR[c]))
    for vn, v in VAL:
        for gn in ("sec", "cl", "ln", "w"):
            k = running(v, Ly[gn]) % N
            out.append((f"sum of {vn} over all earlier runes of the {gn}", k))
            out.append((f"sum of {vn} over all earlier runes of the {gn}, with place mod 5", k * 5 + Ly["j"] % 5))
        cs = np.cumsum(v)
        for n in range(2, 13):
            k = np.zeros(len(c), dtype=np.int64); k[n:] = (cs[n - 1:-1] - np.r_[0, cs[:-n - 1]]) % N if n < len(c) else 0
            # runes before the section start do not count: mask the first n runes of each section
            m = np.zeros(len(c), dtype=bool)
            for s in np.unique(Ly["sec"]):
                i0 = np.flatnonzero(Ly["sec"] == s)[0]; m[i0:i0 + n] = True
            k = np.where(m, N + 1, k)
            out.append((f"sum of {vn} over the last {n} runes", k))
    # word level
    w = Ly["w"]; nw = int(w.max()) + 1
    for vn, v in VAL:
        ws = np.bincount(w, weights=v, minlength=nw).astype(np.int64)
        wsec = np.zeros(nw, dtype=np.int64); wsec[w] = Ly["sec"]; wcl = np.zeros(nw, dtype=np.int64); wcl[w] = Ly["cl"]
        prev1 = np.r_[0, ws[:-1]]; prev2 = prev1 + np.r_[0, 0, ws[:-2]]
        cum_sec = running(ws, wsec); cum_cl = running(ws, wcl)
        for fn, f in (("word before", prev1), ("two words before", prev2), ("all words before in the section", cum_sec), ("all words before in the sentence", cum_cl)):
            for mod in (29, 5, 7, 10, 28):
                k = f[w] % mod
                if mod == 29:
                    out.append((f"{vn} sum of {fn} mod {mod}", k))
                out.append((f"{vn} sum of {fn} mod {mod}, place mod 5", k * 5 + Ly["j"] % 5))
                out.append((f"{vn} sum of {fn} mod {mod}, place", k * 16 + np.minimum(Ly["j"], 15)))
    return out


def scan(Ly, c, label, show=6):
    res = []
    for nm, k in tests(Ly, c):
        v, z = ioc_z(k, c); res.append((z, nm, v))
    zz = np.array([r[0] for r in res]); res.sort(reverse=True)
    print(f"{label}: {len(res)} tests, mean z {zz.mean():+.2f}, sd {zz.std():.2f}; largest: " + "; ".join(f"{nm}: {v:.3f} (z {z:+.1f})" for z, nm, v in res[:show]), flush=True)


if __name__ == "__main__":
    rng = np.random.default_rng(37)
    Ly = layout(); c = Ly["c"]
    scan(Ly, c, "sections 7-15")
    cs = c.copy()
    for s in np.unique(Ly["sec"]):
        m = Ly["sec"] == s; cs[m] = rng.permutation(cs[m])
    scan(Ly, cs, "null (runes shuffled inside each section)", 3)
    eng = np.array(prose_corpus("runes", "train")[:len(c)], dtype=np.int64); T = np.array([rng.permutation(N) for _ in range(N)])
    out = np.zeros(len(c), dtype=np.int64); tot = 0; last = -1
    for i in range(len(c)):
        if Ly["sec"][i] != last:
            tot = 0; last = Ly["sec"][i]
        out[i] = T[tot % N, eng[i]]; tot += int(out[i])
    scan(Ly, out, "control (key = sum of all earlier cipher runes of the section, any tableau)", 3)
    T5 = np.array([[rng.permutation(N) for _ in range(5)] for _ in range(N)]); out = np.zeros(len(c), dtype=np.int64); w = Ly["w"]; prevsum = 0; cur = 0; curw = -1
    for i in range(len(c)):
        if w[i] != curw:
            prevsum = cur; cur = 0; curw = w[i]
        out[i] = T5[prevsum % N, Ly["j"][i] % 5, eng[i]]; cur += int(PR[out[i]])
    scan(Ly, out, "control (word key = prime sum of the cipher word before, five alphabets per key value)", 3)
