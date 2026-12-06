"""Affine key from a stream:  c = a * p + b   or   c = a * (p + b)   (mod 29),
with multiplier a and shift b both taken from one key stream.  This is the simplest key-driven
cipher that fits the five-apart echo (alphabet of place j reused at place j + 5 of the word)
AND the finding that the alphabets are not shifts of each other.
Key index n of a rune: the word-indexed laws A, B, C of word_key_sweep.py (per section / through
the text) and the plain rune number (law R).  Taps: (a, b) = (s[n], s[n+d]) for d = 1, 2, 3, 5,
(s[2n], s[2n+1]) and (s[2n+1], s[2n]).  Places with a = 0 are left out.
Score: index of coincidence of the deciphered runes as z against flat (English: several hundred).
Usage: affine_sweep.py part parts"""
import sys, os, time
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
import word_key_sweep as W
N = 29
INV = np.array([0] + [pow(x, N - 2, N) for x in range(1, N)])
C = W.C; NR = W.NR
LAWS = dict(W.LAWS)
r_sec = np.concatenate([np.arange(len(lp.idx(S[k]))) for k in range(7, 16)])
LAWS["R sec"] = r_sec; LAWS["R all"] = np.arange(NR)
TAPS = [("n, n+1", 1, 0, 1, 1), ("n, n+2", 1, 0, 1, 2), ("n, n+3", 1, 0, 1, 3), ("n, n+5", 1, 0, 1, 5), ("2n, 2n+1", 2, 0, 2, 1), ("2n+1, 2n", 2, 1, 2, 0)]


def score(s, n, noff, tap, c=None, B=200):
    """returns (noff, 2) z values for the two forms."""
    c = C if c is None else c
    _, ma, oa, mb, ob = tap
    out = np.empty((noff, 2))
    for st in range(0, noff, B):
        o = np.arange(st, min(st + B, noff))
        a = s[o[:, None] + ma * n[None, :] + oa]; b = s[o[:, None] + mb * n[None, :] + ob]
        ia = INV[a]; ok = a != 0
        for f in (0, 1):
            p = ((c[None, :] - b) * ia) % N if f == 0 else (c[None, :] * ia - b) % N
            p = np.where(ok, p, N)
            t = np.bincount(((np.arange(len(o)) * (N + 1))[:, None] + p).ravel(), minlength=len(o) * (N + 1)).reshape(len(o), N + 1)[:, :N].astype(float)
            m = t.sum(1); pairs = m * (m - 1) / 2
            out[st:st + len(o), f] = ((t * (t - 1)).sum(1) / 2 - pairs / N) / np.sqrt(np.maximum(pairs / N * (1 - 1 / N), 1e-9))
    return out


if __name__ == "__main__":
    part, parts = int(sys.argv[1]), int(sys.argv[2])
    t0 = time.time(); rng = np.random.default_rng(7)
    os.environ["EXPR_NOFF"] = "20001"; os.environ["EXPR_LIM"] = "3200000"
    _argv = sys.argv; sys.argv = ["x"]
    import expr_sweep as e
    sys.argv = _argv
    l1 = e.gen_level1()
    import shift_sweep as ss
    import shift_sweep3 as s3
    funcs, _ = s3.build()
    streams = dict(ss.STREAMS); streams.update({k: np.asarray(v) for k, v in funcs.items()}); streams.update(l1)
    if part == 0:
        from fingerprint import prose_corpus
        eng = np.array(prose_corpus("runes", "train")[:NR]); nulls = rng.random(NR) < 0.10
        name0 = "phi(n)" if "phi(n)" in streams else list(streams)[0]
        s0 = (np.asarray(streams[name0]) % N).astype(np.int64); n = LAWS["A sec"]
        a = s0[777 + 2 * n]; b = s0[777 + 2 * n + 1]
        ctl = np.where(nulls | (a == 0), rng.integers(0, N, NR), (a * eng + b) % N)
        z = score(s0, n, 1200, TAPS[4], c=ctl)
        print(f"control ({name0}, law A sec, taps 2n / 2n+1, offset 777, 10 % nulls): z = {z[:, 0].max():.0f} at offset {int(z[:, 0].argmax())}; other offsets at most {np.sort(z[:, 0])[-2]:.1f}; wrong form at most {z[:, 1].max():.1f}")
        sys.stdout.flush()
    names = sorted(streams)[part::parts]
    best = []
    for i, name in enumerate(names):
        s = (np.asarray(streams[name]) % N).astype(np.int64)
        for law, n in LAWS.items():
            for tap in TAPS:
                need = tap[1] * int(n.max()) + 6
                m = min(1001, len(s) - need - 1)
                if m < 1:
                    continue
                z = score(s, n, m, tap)
                k = int(z.argmax()); best.append((float(z.ravel()[k]), name, law, tap[0], k // 2, ("(c-b)/a", "c/a-b")[k % 2]))
        if len(best) > 3000:
            best.sort(reverse=True); del best[300:]
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{len(names)} streams, largest z so far {max(best)[0]:.2f}  [{time.time() - t0:.0f}s]"); sys.stdout.flush()
    best.sort(reverse=True)
    print(f"affine sweep part {part}/{parts}: {len(names)} streams x 8 index laws x 6 tap pairs x 2 forms, offsets 0-1000; largest z:")
    for z, name, law, tap, o, form in best[:8]:
        print(f"   z = {z:6.2f}  {name}  law {law}  taps {tap}  offset {o}  {form}")
    print(f"[{time.time() - t0:.0f}s]")
