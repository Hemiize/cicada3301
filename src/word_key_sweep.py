"""Key streams indexed by WORD, not by rune (follows from the five-apart echo inside words).
If every word takes its alphabets from a key stream and place j uses the same key element as
place j + 5, the key index of rune j of word w is one of
  law A   5 * w + (j mod 5)                       (each word takes the next 5 key elements)
  law B   (runes before the word) + (j mod 5)     (key runs with the runes, wraps inside a long word)
  law C   (sum of min(length, 5) over the words before) + (j mod 5)   (no key element is skipped)
with w counted inside the section (key restarts) or through sections 7-15.
Test without assuming any tableau: runes whose key value mod 29 is equal share an alphabet, so
the table 'key value x rune' is not flat (chi-square, 784 degrees of freedom).  A hit is far
above z = 10.  Usage: word_key_sweep.py main | expr1 | expr2 part parts"""
import sys, os, time
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
from words2 import word_spans2
N = 29


def laws():
    out = {}
    cs = []; base_w = 0; base_r = 0; base_c = 0
    idx = {k: [] for k in ("A sec", "B sec", "C sec", "A all", "B all", "C all")}
    for k in range(7, 16):
        c = np.array(lp.idx(S[k])); cs.append(c)
        comp = 0
        for w, (a, b) in enumerate(word_spans2(S[k])):
            j = np.arange(b - a) % 5
            idx["A sec"].append(5 * w + j); idx["A all"].append(5 * (base_w + w) + j)
            idx["B sec"].append(a + j); idx["B all"].append(base_r + a + j)
            idx["C sec"].append(comp + j); idx["C all"].append(base_c + comp + j)
            comp += min(b - a, 5)
        base_w += w + 1; base_r += len(c); base_c += comp
    return np.concatenate(cs), {k: np.concatenate(v) for k, v in idx.items()}


C, LAWS = laws()
NR = len(C)
COL = np.bincount(C, minlength=N).astype(float)


def chi_offsets(s, n, noff, B=250):
    """chi-square of the table (s[o + n] , rune) for o = 0..noff-1."""
    out = np.empty(noff)
    for a in range(0, noff, B):
        o = np.arange(a, min(a + B, noff))
        key = s[o[:, None] + n[None, :]]
        flat = (np.arange(len(o)) * (N * N))[:, None] + key * N + C[None, :]
        t = np.bincount(flat.ravel(), minlength=len(o) * N * N).reshape(len(o), N, N).astype(float)
        row = t.sum(2, keepdims=True); e = row * COL[None, None, :] / NR
        with np.errstate(divide="ignore", invalid="ignore"):
            x = np.where(e > 0, (t - e) ** 2 / e, 0).sum((1, 2))
        df = ((row[:, :, 0] > 0).sum(1) - 1) * (N - 1)
        out[a:a + len(o)] = (x - df) / np.sqrt(2 * np.maximum(df, 1))
    return out


def sweep(streams, noff, label, t0):
    best = []
    for i, (name, s) in enumerate(streams.items()):
        s = (np.asarray(s) % N).astype(np.int64)
        for law, n in LAWS.items():
            m = min(noff, len(s) - int(n.max()) - 1)
            if m < 1:
                continue
            z = chi_offsets(s, n, m)
            o = int(z.argmax()); best.append((float(z[o]), name, law, o, m))
        if len(best) > 4000:
            best.sort(reverse=True); del best[400:]
        if (i + 1) % 200 == 0:
            print(f"  {i + 1} streams, largest z so far {max(best)[0]:.2f}  [{time.time() - t0:.0f}s]"); sys.stdout.flush()
    best.sort(reverse=True)
    print(f"{label}: {len(streams)} streams x 6 index laws; largest z:")
    for z, name, law, o, m in best[:8]:
        print(f"   z = {z:5.2f}  {name}  law {law}  offset {o} (of {m})")
    sys.stdout.flush()


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "main"
    t0 = time.time()
    rng = np.random.default_rng(7)
    os.environ["EXPR_NOFF"] = "9001"; os.environ["EXPR_LIM"] = "3200000"
    _argv = sys.argv; sys.argv = ["x"]
    import expr_sweep as e
    sys.argv = _argv
    l1 = e.gen_level1()
    # control: English runes on the real word pattern, 10 % nulls, 29 random alphabets, key = a level-1 stream at offset 777, law A per section
    from fingerprint import prose_corpus
    eng = np.array(prose_corpus("runes", "train")[:NR]); nulls = rng.random(NR) < 0.10
    TAB = np.array([rng.permutation(N) for _ in range(N)])
    name0 = list(l1)[3]; s0 = (np.asarray(l1[name0]) % N).astype(np.int64)
    saved = C.copy()
    C[:] = np.where(nulls, rng.integers(0, N, NR), TAB[s0[777 + LAWS["A sec"]], eng])
    COL[:] = np.bincount(C, minlength=N)
    z = chi_offsets(s0, LAWS["A sec"], 1500)
    print(f"control ({name0}, law A sec, offset 777, 10 % nulls): z = {z.max():.1f} at offset {int(z.argmax())}; other offsets: median {np.median(z):.2f}, max {np.sort(z)[-2]:.2f}")
    C[:] = saved; COL[:] = np.bincount(C, minlength=N)
    if mode == "main":
        import shift_sweep as ss
        import shift_sweep3 as s3
        funcs, _ = s3.build()
        streams = dict(ss.STREAMS); streams.update({k: np.asarray(v) for k, v in funcs.items()})
        print(f"{len(streams)} main streams, shortest {min(len(v) for v in streams.values())}  [{time.time() - t0:.0f}s]"); sys.stdout.flush()
        sweep(streams, 3001, "main streams, offsets 0-3000", t0)
        sweep(l1, 3001, "one-level sequences, offsets 0-3000", t0)
    else:
        part, parts = int(sys.argv[2]), int(sys.argv[3])
        l2 = e.gen_level2(l1)
        names = sorted(l2)[part::parts]
        sweep({k: l2[k] for k in names}, 301, f"two-level sequences part {part}/{parts}, offsets 0-300", t0)
    print(f"[{time.time() - t0:.0f}s]")
