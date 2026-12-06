"""Multiplier-and-shift key (affine), each section alone.
  c = a * p + b   or   c = a * (p + b)   (mod 29),   a and b both taken from one key stream.
affine_sweep.py did this on sections 7-15 pooled; a key that belongs to one section is diluted
there.  Here sections 7, 8, 9, 11-15 are deciphered separately.
Index laws inside the section: R (rune number), A, B, C (five key places per word), see
section_sweep.py.  Taps (a, b) = (s[n], s[n+d]) for d = 1, 2, 3, 5, (s[2n], s[2n+1]), (s[2n+1], s[2n]).
Score: index of coincidence of the deciphered runes as z against flat.  English with 10 % fillers
gives z of about 50 (700 runes) to 250 (3,300 runes); chance maximum of the whole sweep is about 6.
Usage: section_affine.py control | part parts [noff]"""
import sys, os, time
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import section_sweep as SS
N = 29
INV = np.array([0] + [pow(x, N - 2, N) for x in range(1, N)])
TAPS = [("n, n+1", 1, 0, 1, 1), ("n, n+2", 1, 0, 1, 2), ("n, n+3", 1, 0, 1, 3), ("n, n+5", 1, 0, 1, 5),
        ("2n, 2n+1", 2, 0, 2, 1), ("2n+1, 2n", 2, 1, 2, 0)]
FORMS = ("(c-b)/a", "c/a-b")


def score(s, c, n, noff, tap, B=400):
    """(noff, 2) z values: index of coincidence of the deciphered section for both forms."""
    _, ma, oa, mb, ob = tap
    out = np.empty((noff, 2))
    for st in range(0, noff, B):
        o = np.arange(st, min(st + B, noff)); nb = len(o)
        a = s[o[:, None] + ma * n[None, :] + oa]; b = s[o[:, None] + mb * n[None, :] + ob]
        ia = INV[a]; ok = a != 0
        base = (np.arange(nb) * (N + 1))[:, None]
        for f in (0, 1):
            p = ((c[None, :] - b) * ia) % N if f == 0 else (c[None, :] * ia - b) % N
            p = np.where(ok, p, N)
            t = np.bincount((base + p).ravel(), minlength=nb * (N + 1)).reshape(nb, N + 1)[:, :N].astype(float)
            m = t.sum(1); pairs = m * (m - 1) / 2
            out[st:st + nb, f] = ((t * (t - 1)).sum(1) / 2 - pairs / N) / np.sqrt(np.maximum(pairs / N * (1 - 1 / N), 1e-9))
    return out


def streams_all(t0):
    os.environ["EXPR_NOFF"] = "9001"; os.environ["EXPR_LIM"] = "3200000"
    _argv = sys.argv; sys.argv = ["x"]
    import expr_sweep as e
    sys.argv = _argv
    l1 = e.gen_level1()
    import shift_sweep as ss
    import shift_sweep3 as s3
    funcs, _ = s3.build()
    st = dict(ss.STREAMS); st.update({k: np.asarray(v) for k, v in funcs.items()})
    st.update({"L1 " + k: v for k, v in l1.items()})
    return st


if __name__ == "__main__":
    t0 = time.time(); rng = np.random.default_rng(5)
    st = streams_all(t0)
    if sys.argv[1] == "control":
        from fingerprint import prose_corpus
        name0 = sorted(k for k in st if k.startswith("L1 "))[3]
        s0 = (np.asarray(st[name0]) % N).astype(np.int64)
        for k in (7, 12, 15):
            c, idx, place = SS.DATA[k]; nr = len(c); n = idx["A"]
            eng = np.array(prose_corpus("runes", "train")[:nr]); nulls = rng.random(nr) < 0.10
            a = s0[777 + 2 * n]; b = s0[777 + 2 * n + 1]
            ctl = np.where(nulls | (a == 0), rng.integers(0, N, nr), (a * eng + b) % N)
            z = score(s0, ctl, n, 1200, TAPS[4])
            print(f"control section {k} ({nr} runes), {name0}, law A, taps 2n / 2n+1, offset 777, 10 % fillers: "
                  f"z = {z[:, 0].max():.0f} at offset {int(z[:, 0].argmax())}; other offsets at most {np.sort(z[:, 0])[-2]:.1f}; wrong form at most {z[:, 1].max():.1f}")
        print(f"[{time.time() - t0:.0f}s]"); sys.exit()
    part, parts = int(sys.argv[1]), int(sys.argv[2])
    noff = int(sys.argv[3]) if len(sys.argv) > 3 else 1001
    names = sorted(st)[part::parts]
    best = []; ntest = 0; allmax = []
    for i, name in enumerate(names):
        s = (np.asarray(st[name]) % N).astype(np.int64)
        for k in SS.SECS:
            c, idx, place = SS.DATA[k]
            for law in "RABC":
                n = idx[law]
                for tap in TAPS:
                    need = max(tap[1], tap[3]) * int(n.max()) + 6
                    m = min(noff, len(s) - need - 1)
                    if m < 1:
                        continue
                    z = score(s, c, n, m, tap); ntest += z.size
                    j = int(z.argmax()); best.append((float(z.ravel()[j]), k, name, law, tap[0], j // 2, FORMS[j % 2]))
        if len(best) > 4000:
            best.sort(reverse=True); del best[200:]
        if (i + 1) % 10 == 0:
            print(f"  {i + 1} / {len(names)} streams  largest z so far {max(best)[0]:.2f}  [{time.time() - t0:.0f}s]"); sys.stdout.flush()
    best.sort(reverse=True)
    print(f"affine key, each section alone, part {part}/{parts}: {len(names)} streams, {ntest:,} tests, offsets 0-{noff - 1}; largest z:")
    for z, k, name, law, tap, o, form in best[:10]:
        print(f"   z = {z:6.2f}  section {k:2d}  {name}  law {law}  taps {tap}  offset {o}  {form}")
    print(f"[{time.time() - t0:.0f}s]")
