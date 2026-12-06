"""Law D: ONE key value per word (taken from a key stream by the number of the word), which
fixes the alphabets of all places of that word.  Runes at the same place class (place mod 5)
of words with the same key value mod 29 then share an alphabet.  Tableau-free chi-square of
'key value x rune', summed over the 5 place classes; words counted inside the section and
through sections 7-15; also the key taken per clause (sentence) and per line.
Usage: word_key_sweep_d.py main | expr2 part parts"""
import sys, os, time
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
from words2 import word_spans2
N = 29


def build():
    cs = []; pl = []; units = {k: [] for k in ("word sec", "word all", "clause sec", "clause all", "line sec", "line all")}
    bw = bc = bl = 0
    for k in range(7, 16):
        text = S[k]
        c = []; place = []; w = cl = ln = 0; cur = False; j = 0
        uw = []; uc = []; ul = []
        for ch in text:
            if ch in lp.RUNE_IDX:
                if not cur:
                    cur = True; j = 0
                c.append(lp.RUNE_IDX[ch]); place.append(j % 5); uw.append(w); uc.append(cl); ul.append(ln); j += 1
            elif ch == chr(10):
                ln += 1
            elif ch in "/%":
                continue
            else:
                if cur:
                    w += 1; cur = False
                if ch == ".":
                    cl += 1
        if cur:
            w += 1
        cs.append(np.array(c)); pl.append(np.array(place))
        units["word sec"].append(np.array(uw)); units["word all"].append(np.array(uw) + bw)
        units["clause sec"].append(np.array(uc)); units["clause all"].append(np.array(uc) + bc)
        units["line sec"].append(np.array(ul)); units["line all"].append(np.array(ul) + bl)
        bw += w; bc += cl + 1; bl += ln + 1
    return np.concatenate(cs), np.concatenate(pl), {k: np.concatenate(v) for k, v in units.items()}


C, PL, UNITS = build()
SUB = [np.nonzero(PL == r)[0] for r in range(5)]


def chi_offsets(s, n, noff, c, B=400):
    out = np.empty(noff); col = np.bincount(c, minlength=N).astype(float); nr = len(c)
    for a in range(0, noff, B):
        o = np.arange(a, min(a + B, noff))
        key = s[o[:, None] + n[None, :]]
        flat = (np.arange(len(o)) * (N * N))[:, None] + key * N + c[None, :]
        t = np.bincount(flat.ravel(), minlength=len(o) * N * N).reshape(len(o), N, N).astype(float)
        row = t.sum(2, keepdims=True); e = row * col[None, None, :] / nr
        with np.errstate(divide="ignore", invalid="ignore"):
            x = np.where(e > 0, (t - e) ** 2 / e, 0).sum((1, 2))
        df = ((row[:, :, 0] > 0).sum(1) - 1) * (N - 1)
        out[a:a + len(o)] = (x - df) / np.sqrt(2 * np.maximum(df, 1))
    return out


def zlaw(s, n, noff):
    """sum over the 5 place classes, as one z"""
    return sum(chi_offsets(s, n[ix], noff, C[ix]) for ix in SUB) / np.sqrt(5)


def sweep(streams, noff, label, t0):
    best = []
    for i, (name, s) in enumerate(streams.items()):
        s = (np.asarray(s) % N).astype(np.int64)
        for law, n in UNITS.items():
            m = min(noff, len(s) - int(n.max()) - 1)
            if m < 1:
                continue
            z = zlaw(s, n, m); o = int(z.argmax()); best.append((float(z[o]), name, law, o, m))
        if len(best) > 4000:
            best.sort(reverse=True); del best[400:]
        if (i + 1) % 300 == 0:
            print(f"  {i + 1} streams, largest z so far {max(best)[0]:.2f}  [{time.time() - t0:.0f}s]"); sys.stdout.flush()
    best.sort(reverse=True)
    print(f"{label}: {len(streams)} streams x 6 units; largest z:")
    for z, name, law, o, m in best[:8]:
        print(f"   z = {z:5.2f}  {name}  key per {law}  offset {o} (of {m})")
    sys.stdout.flush()


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "main"
    t0 = time.time(); rng = np.random.default_rng(7)
    os.environ["EXPR_NOFF"] = "9001"; os.environ["EXPR_LIM"] = "3200000"
    _argv = sys.argv; sys.argv = ["x"]
    import expr_sweep as e
    sys.argv = _argv
    l1 = e.gen_level1()
    from fingerprint import prose_corpus
    eng = np.array(prose_corpus("runes", "train")[:len(C)]); nulls = rng.random(len(C)) < 0.10
    TAB = rng.permuted(np.tile(np.arange(N), (N, 5, 1)), axis=2)                 # [key value, place class] -> alphabet
    name0 = list(l1)[5]; s0 = (np.asarray(l1[name0]) % N).astype(np.int64)
    saved = C.copy()
    C[:] = np.where(nulls, rng.integers(0, N, len(C)), TAB[s0[777 + UNITS["word sec"]], PL, eng])
    z = zlaw(s0, UNITS["word sec"], 1500)
    print(f"control ({name0}, one key value per word, offset 777, 10 % nulls): z = {z.max():.1f} at offset {int(z.argmax())}; other offsets: median {np.median(z):.2f}, second {np.sort(z)[-2]:.2f}")
    C[:] = saved
    # periodic word key: class = word number mod P
    def period(n, pmax):
        out = np.zeros(pmax + 1)
        kappa = [float((np.bincount(C[ix], minlength=N) / len(ix)) @ (np.bincount(C[ix], minlength=N) / len(ix))) for ix in SUB]
        for P in range(1, pmax + 1):
            coin = pairs = var = 0.0
            for r, ix in enumerate(SUB):
                t = np.bincount((n[ix] % P) * N + C[ix], minlength=P * N).reshape(P, N); sz = t.sum(1)
                pr = float((sz * (sz - 1)).sum()) / 2
                coin += float((t * (t - 1)).sum()) / 2 - pr * kappa[r]; var += pr * kappa[r] * (1 - kappa[r])
            out[P] = coin / np.sqrt(max(var, 1e-9))
        return out
    if mode == "main":
        for law, n in UNITS.items():
            pm = min(3000, int(n.max()) // 2)
            z = period(n, pm); top = np.argsort(-z)[:5]
            print(f"periodic key per {law}, periods 1-{pm}: mean z {z[1:].mean():+.2f}, sd {z[1:].std():.2f}; largest " + ", ".join(f"{z[p]:.2f} (P = {p})" for p in top) + f"  [{time.time() - t0:.0f}s]"); sys.stdout.flush()
        import shift_sweep as ss
        import shift_sweep3 as s3
        funcs, _ = s3.build()
        streams = dict(ss.STREAMS); streams.update({k: np.asarray(v) for k, v in funcs.items()})
        sweep(streams, 3001, "main streams, offsets 0-3000", t0)
        sweep(l1, 3001, "one-level sequences, offsets 0-3000", t0)
    else:
        part, parts = int(sys.argv[2]), int(sys.argv[3])
        l2 = e.gen_level2(l1)
        names = sorted(l2)[part::parts]
        sweep({k: l2[k] for k in names}, 301, f"two-level sequences part {part}/{parts}, offsets 0-300", t0)
    print(f"[{time.time() - t0:.0f}s]")
