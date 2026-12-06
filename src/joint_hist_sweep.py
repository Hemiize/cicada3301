"""Alphabet-independent stream tests on whole sections and on the whole unsolved text.
For a key stream s at offset o, positions are grouped into classes; inside a class a
polyalphabetic cipher is one fixed substitution, so the cipher runes of a class are
English-like (kappa 1.7) instead of flat.  Statistic: sum over (class, rune) cells of
count^2, as a z-score over all offsets.
  V1  class = s_(o+i)                    any cipher c = F(p; s) with 29 alphabets
  V2  class = (s_(o+i), c_(i-1))         any cipher c = F(p; s, previous cipher rune)
  V3  class = s_(o+i), rune = c_i - c_(i-1)   cipher-autokey plus stream, any alphabet
All need the key to stay aligned over the window (no skipped key elements)."""
import sys, os, time
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as win
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
import shift_sweep as ss
import shift_sweep3 as s3
from fingerprint import english_corpus

N = 29
rng = np.random.default_rng(13)


def stat_all(sym, ncell, s):
    """sym: per-rune cell base (already multiplied so that sym + s is the cell index).
    Returns sum of squared cell counts for every offset."""
    n = len(sym)
    W = win(s, n)
    out = np.empty(len(W), dtype=np.float64)
    B = max(1, min(512, 4_000_000 // n))
    for a in range(0, len(W), B):
        blk = W[a:a + B] + sym[None, :]
        b = len(blk)
        blk = blk + (np.arange(b, dtype=np.int64) * ncell)[:, None]
        h = np.bincount(blk.ravel(), minlength=b * ncell).reshape(b, ncell).astype(np.float64)
        out[a:a + b] = (h * h).sum(1)
    return out


def variants(c):
    c = np.asarray(c, dtype=np.int64)
    v1 = (c * N, N * N)
    v2 = ((c[1:] * N + c[:-1]) * N, N ** 3)
    v3 = (((c[1:] - c[:-1]) % N) * N, N * N)
    return {"V1": v1, "V2": v2, "V3": v3}


if __name__ == "__main__":
    funcs, _ = s3.build()
    streams = dict(ss.STREAMS); streams.update(funcs)
    streams = {k: np.asarray(v, dtype=np.int64)[:20200] for k, v in streams.items() if len(v) >= 16000}
    print(len(streams), "streams of up to 20,200 values"); sys.stdout.flush()
    secs = {k: np.array(lp.idx(S[k])) for k in range(7, 16)}
    windows = [(f"sec {k}", secs[k]) for k in (7, 8, 9, 11, 12, 13, 14, 15)]
    windows.append(("whole text 7-15", np.concatenate([secs[k] for k in range(7, 16)])))
    windows.append(("whole text without sec 10", np.concatenate([secs[k] for k in range(7, 16) if k != 10])))
    # controls
    eng = np.array(english_corpus(6000)[500:500 + 3316])
    first = list(streams)[0]
    ks = streams[first][777:777 + len(eng)]
    A = [rng.permutation(N) for _ in range(N)]
    c1 = np.array([A[int(k)][int(p)] for p, k in zip(eng[:729], ks)])
    m = rng.integers(1, N, N); q = rng.integers(0, N, N)
    c2 = np.zeros(len(eng), dtype=np.int64); prev = 0
    for i, (p, k) in enumerate(zip(eng, ks)):
        prev = (p * m[k] + q[prev] + k) % N; c2[i] = prev
    c3 = np.cumsum([A[int(k)][int(p)] for p, k in zip(eng[:729], ks)]) % N
    ctrl = [("control V1 (729 runes, 29 unrelated alphabets)", c1, "V1"),
            ("control V2 (3,316 runes, alphabet from key and previous cipher rune)", c2, "V2"),
            ("control V3 (729 runes, autokey over 29 unrelated alphabets)", c3, "V3")]
    for name, c, v in ctrl:
        sym, ncell = variants(c)[v]
        st = stat_all(sym, ncell, streams[first])
        z = (st - st.mean()) / st.std()
        print(f"{name}: z = {z.max():.1f} at offset {int(z.argmax())} (true 777{'/778' if v != 'V1' else ''})"); sys.stdout.flush()
    best = {}
    t0 = time.time()
    for sname, s in streams.items():
        for direction in (1, -1):
            sv = np.ascontiguousarray(s if direction == 1 else s[::-1])
            for wname, c in windows:
                for v, (sym, ncell) in variants(c).items():
                    if len(sv) - len(sym) < 200:
                        continue
                    st = stat_all(sym, ncell, sv)
                    z = (st - st.mean()) / st.std()
                    o = int(z.argmax())
                    key = (wname, v)
                    if key not in best or z[o] > best[key][0]:
                        best[key] = (float(z[o]), f"{sname} dir {direction:+d} offset {o}", float(z[0]))
        print(f"  {sname} done [{time.time() - t0:.0f}s]"); sys.stdout.flush()
    print("\nbest z per window and variant (noise maximum about 5-5.5):")
    for (wname, v), (z, d, z0) in best.items():
        print(f"  {wname:26s} {v}: z = {z:5.1f}  {d}")
