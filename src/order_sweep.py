"""Key applied in another reading order than the published one.
The cipher runes stay where they are, but the key stream is assumed to run through each
section in a different order: lines right-to-left, words right-to-left, alternating line
direction (boustrophedon), pages or lines in reverse sequence, whole section backwards.
For every order, stream, key offset 0-3,000 and both signs: index of coincidence of
(c - s) and (c + s) over a whole section (order-free, alphabet shift-free).  Also the class
test (runes grouped by key value mod 29), which needs no arithmetic at all.
English gives z in the dozens; noise is below about 5."""
import sys, os, time
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
_argv = sys.argv; sys.argv = ["x"]
import lp
from solved import S
import shift_sweep as ss, shift_sweep3 as s3
from fingerprint import prose_corpus
sys.argv = _argv
N = 29
NOFF = 3001


def structure(text):
    """per rune: (page, line, word) running numbers"""
    pg = ln = wd = 0; out = []; inword = False
    for ch in text:
        if ch in lp.RUNE_IDX:
            out.append((pg, ln, wd)); inword = True
        elif ch == "%":
            pg += 1
        elif ch in "/\n":
            if ch == "/":
                ln += 1
        else:
            if inword:
                wd += 1; inword = False
    return np.array(out)


def orders(text):
    st = structure(text); n = len(st); idx = np.arange(n)
    pg, ln, wd = st[:, 0], st[:, 1], st[:, 2]
    o = {}
    o["section backwards"] = idx[::-1]
    o["lines right-to-left"] = np.lexsort((-idx, ln))
    o["words right-to-left"] = np.lexsort((-idx, wd))
    o["boustrophedon"] = np.lexsort((np.where(ln % 2 == 1, -idx, idx), ln))
    o["lines in reverse sequence"] = np.lexsort((idx, -ln))
    o["pages in reverse sequence"] = np.lexsort((idx, -pg))
    o["words in reverse sequence"] = np.lexsort((idx, -wd))
    o["columns (line position first)"] = np.lexsort((ln, idx - np.array([np.argmax(ln == l) for l in ln])))
    return o


def zmax(c, s):
    """c: runes in key order (n,), s: stream mod 29 (long).  Returns best (z, offset, variant)."""
    n = len(c); noff = min(NOFF, len(s) - n)
    if noff < 1:
        return (-9, 0, "")
    W = sliding_window_view(s, n)[:noff]
    rows = (np.arange(noff) * N)[:, None]
    pairs = n * (n - 1) / 2; sd = np.sqrt(pairs * 28 / 841)
    best = (-9.0, 0, "")
    for name, v in (("c-s", (c[None, :] - W) % N), ("c+s", (c[None, :] + W) % N)):
        h = np.bincount((v + rows).ravel(), minlength=noff * N).reshape(noff, N).astype(np.float64)
        z = (((h * h).sum(1) - n) / 2 - pairs / N) / sd
        i = int(z.argmax())
        if z[i] > best[0]:
            best = (float(z[i]), i, name)
    # class test: joint histogram of (key value, rune); statistic = sum over classes of within-class coincidences
    h2 = np.bincount((W * N + c[None, :] + rows * N).ravel(), minlength=noff * N * N).reshape(noff, N, N).astype(np.float64)
    cls = h2.sum(2)
    co = ((h2 * h2).sum(2) - cls).sum(1) / 2; pr = (cls * (cls - 1) / 2).sum(1)
    z = (co - pr / N) / np.sqrt(np.maximum(pr, 1) * 28 / 841)
    i = int(z.argmax())
    if z[i] > best[0]:
        best = (float(z[i]), i, "class")
    return best


if __name__ == "__main__":
    t0 = time.time()
    funcs, _ = s3.build()
    streams = {k: np.asarray(v[:20000]) % N for k, v in list(ss.STREAMS.items()) + list(funcs.items()) if len(v) >= 6500}
    secs = [k for k in range(7, 16) if len(lp.idx(S[k])) > 100]
    data = {k: (np.array(lp.idx(S[k])), orders(S[k])) for k in secs}
    print(f"{len(streams)} streams, {len(next(iter(data.values()))[1])} orders, offsets 0-{NOFF - 1}"); sys.stdout.flush()
    # control: English, section-8 layout, key primes from offset 500 running lines right-to-left
    c8, o8 = data[8]
    eng = np.array(prose_corpus("runes", "test")[:len(c8)])
    perm = o8["lines right-to-left"]
    ct = np.zeros(len(c8), dtype=np.int64); ct[perm] = (eng[perm] + streams["primes"][500:500 + len(c8)]) % N
    print("control (English in section 8 layout, primes from offset 500 along lines right-to-left):", zmax(ct[perm], streams["primes"]), "| in published order:", zmax(ct, streams["primes"])); sys.stdout.flush()
    best = []
    for oi, oname in enumerate(next(iter(data.values()))[1]):
        top = (-9, )
        for sname, s in streams.items():
            for k in secs:
                c, od = data[k]
                z, off, var = zmax(c[od[oname]], s)
                best.append((z, oname, sname, k, off, var))
                if z > top[0]:
                    top = (z, sname, k, off, var)
        print(f"{oname}: best {top}  [{time.time() - t0:.0f}s]"); sys.stdout.flush()
    best.sort(reverse=True)
    print("largest overall:")
    for b in best[:10]:
        print("  z = %.2f  %s  %s  sec %d  offset %d  %s" % b)
    rng = np.random.default_rng(0)
    print("noise (random runes, section sizes, 50 streams):", round(max(zmax(rng.integers(0, N, len(data[k][0])), s)[0] for k in secs for s in list(streams.values())[:50]), 2))
