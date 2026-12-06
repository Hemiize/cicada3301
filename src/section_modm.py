"""Key classes modulo something other than 29.
Every tableau-free sweep so far grouped the runes by (stream value mod 29).  That finds any cipher
c = T[k mod 29][p].  It is blind when the cipher uses the stream value in another way:
   c = p * g^k  (mod 29)          depends on k mod 28   (28 = phi(29), the totient hint)
   a tableau with 26 or 30 rows, a key taken mod 31, 58, 59 or mod 109 (largest Gematria prime) ...
Test: chi-square of the table (stream value mod m) x (cipher rune), standardised per cell, for
m in MODS, each section alone and all sections in one table (key running through the whole text),
index laws R, A, B, C of section_sweep.py.  Second target: the step c_i - c_(i-1) instead of the rune
(chain cipher whose step is picked by the key).
Usage: section_modm.py control | part parts [noff]"""
import sys, os, time
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from solved import S
from words2 import word_spans2
import section_sweep as SS
N = 29
MODS = [26, 28, 30, 31, 58, 59, 109]


def build_all():
    """sections 7-15 as one text (pseudo section 0), key index running through."""
    cs = []; idx = {x: [] for x in "RABC"}; pos = 0; w0 = 0; comp = 0
    for k in range(7, 16):
        c = np.array(lp.idx(S[k])); cs.append(c)
        for a, b in word_spans2(S[k]):
            j = np.arange(b - a) % 5
            idx["R"].append(pos + np.arange(a, b)); idx["A"].append(5 * w0 + j); idx["B"].append(pos + a + j); idx["C"].append(comp + j)
            comp += min(b - a, 5); w0 += 1
        pos += len(c)
    c = np.concatenate(cs)
    out = {x: np.concatenate(v) for x, v in idx.items()}
    assert len(out["R"]) == len(c)
    return c, out


DATA = {k: (SS.DATA[k][0], {x: SS.DATA[k][1][x] for x in "RABC"}) for k in SS.SECS}
DATA[0] = build_all()


def tab(sm, m, c, n, noff, B=200):
    """standard score of the chi-square of (key class x symbol) for offsets 0..noff-1.  c may contain -1 (left out)."""
    ok = c >= 0; cc = c[ok]; nn = n[ok]; nr = len(cc)
    col = np.bincount(cc, minlength=N).astype(float)
    out = np.empty(noff)
    for a in range(0, noff, B):
        o = np.arange(a, min(a + B, noff)); nb = len(o)
        key = sm[o[:, None] + nn[None, :]]
        flat = (np.arange(nb) * (m * N))[:, None] + key * N + cc[None, :]
        t = np.bincount(flat.ravel(), minlength=nb * m * N).reshape(nb, m, N).astype(float)
        row = t.sum(2, keepdims=True); e = row * col[None, None, :] / nr
        with np.errstate(divide="ignore", invalid="ignore"):
            x = np.where(e > 0, (t - e) ** 2 / e, 0).sum((1, 2))
        df = ((row[:, :, 0] > 0).sum(1) - 1) * ((col > 0).sum() - 1)
        out[a:a + nb] = (x - df) / np.sqrt(2 * np.maximum(df, 1))
    return out


def steps(c):
    d = np.full(len(c), -1); d[1:] = (c[1:] - c[:-1]) % N
    d[d == 0] = -1      # the rare doubles are left out: a column of 86 counts against a thin key class blows the chi-square up
    return d


if __name__ == "__main__":
    t0 = time.time(); rng = np.random.default_rng(3)
    import section_affine as SA
    st = SA.streams_all(t0)
    if sys.argv[1] == "control":
        from fingerprint import prose_corpus
        name0 = "p_n" if "p_n" in st else sorted(st)[5]
        raw = np.asarray(st[name0]); G = 2
        for k, m in ((12, 28), (15, 28), (0, 28), (12, 109)):
            c, idx = DATA[k]; nr = len(c); n = idx["R"]
            eng = np.array(prose_corpus("runes", "train")[:nr]); nulls = rng.random(nr) < 0.10
            key = (raw[777 + n] % m).astype(np.int64)
            if m == 28:      # c + 1 = (p + 1) * 2^k  in the group of 1..28 (rune 28 passed through), then fillers
                enc = np.where(eng < 28, ((eng + 1) * np.array([pow(G, int(x), N) for x in key]) % N) - 1, 28)
            else:
                TAB = np.array([rng.permutation(N) for _ in range(m)]); enc = TAB[key, eng]
            ctl = np.where(nulls, rng.integers(0, N, nr), enc)
            for mm in (m, 29):
                z = tab((raw % mm).astype(np.int64), mm, ctl, n, 1200)
                print(f"control section {k} ({nr} runes), key {name0} mod {m} at offset 777, 10 % fillers, tested mod {mm}: "
                      f"{z.max():.1f} at offset {int(z.argmax())}, other offsets at most {np.sort(z)[-2]:.1f}")
        print(f"[{time.time() - t0:.0f}s]"); sys.exit()
    part, parts = int(sys.argv[1]), int(sys.argv[2])
    noff = int(sys.argv[3]) if len(sys.argv) > 3 else 2001
    names = sorted(st)[part::parts]
    acc = SS.Acc(); acc2 = SS.Acc()
    D = {k: steps(DATA[k][0]) for k in DATA}
    for i, name in enumerate(names):
        raw = np.asarray(st[name])
        for m in MODS:
            sm = (raw % m).astype(np.int64)
            if len(np.unique(sm[:5000])) < 3:
                continue
            for k, (c, idx) in DATA.items():
                for law, n in idx.items():
                    mm = min(noff, len(sm) - int(n.max()) - 1)
                    if mm < 1:
                        continue
                    acc.add((k, law, f"rune mod {m}"), tab(sm, m, c, n, mm), name)
                    if law == "R":
                        acc2.add((k, law, f"step mod {m}"), tab(sm, m, D[k], n, mm), name)
        if (i + 1) % 5 == 0:
            print(f"  {i + 1} / {len(names)} streams  [{time.time() - t0:.0f}s]"); sys.stdout.flush()
    acc.report(f"key classes mod {MODS}, part {part}/{parts}, offsets 0-{noff - 1} (section 0 = sections 7-15 as one text)")
    acc2.report(f"the same for the non-zero steps c_i - c_(i-1), law R")
    print(f"[{time.time() - t0:.0f}s]")
