"""Stream key plus a second key with few values (for example a prime stream on top of a
Vigenere with a short keyword, or on top of any fixed shift / Atbash).
For every enumerated sequence s and key offset o the residual r = c -+ s (and the same
with cipher differences) is formed over a whole section or the whole unsolved text.
If s is right, r is English under a short periodic key, so its index of coincidence is
1 + 0.75 / L for keyword length L instead of 1.  z-score from the residual histogram.
Usage: expr_resid_ioc.py part parts"""
import sys, os, time, itertools
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as win
sys.path.insert(0, os.path.dirname(__file__))
os.environ["EXPR_NOFF"] = "4001"; os.environ["EXPR_LIM"] = "3200000"
_argv = sys.argv; sys.argv = ["x"]
import expr_sweep as e
sys.argv = _argv
sys.stdout.reconfigure(encoding="utf-8")

N = 29
WINDOWS = [(w, c) for w, c in e.WINDOWS]


def z_resid(sym, s, noff, sign):
    """IoC z-score of (sym + sign * s[o:o+n]) mod 29 for o < noff.  The chance level is the
    coincidence rate of the convolution of the two histograms (sym alone and the key window
    alone), so a key with few values on top of the non-flat difference histogram gives 0."""
    n = len(sym)
    W = win(s, n)[:noff]
    out = np.empty(len(W))
    B = max(1, 3_000_000 // n)
    for a in range(0, len(W), B):
        blk = (sym[None, :] + sign * W[a:a + B]) % N
        b = len(blk)
        h = np.bincount((blk + (np.arange(b, dtype=np.int64) * N)[:, None]).ravel(), minlength=b * N).reshape(b, N).astype(np.float64)
        out[a:a + b] = ((h * h).sum(1) - n) / 2
    pairs = n * (n - 1) / 2
    # histogram of the key window for every offset, from cumulative counts
    oh = np.zeros((len(s) + 1, N)); oh[np.arange(1, len(s) + 1), (sign * s) % N] = 1
    C = np.cumsum(oh, axis=0)
    Ps = (C[n:n + len(W)] - C[:len(W)]) / n                       # (noff, 29)
    Pc = np.bincount(sym, minlength=N) / n
    circ = Pc[(np.arange(N)[None, :] - np.arange(N)[:, None]) % N]      # circ[v, r] = Pc[r - v]
    kap = ((Ps @ circ) ** 2).sum(1)
    return (out - pairs * kap) / np.sqrt(pairs * kap * (1 - kap))


def test(s29, deep):
    res = []
    for wname, c in WINDOWS:
        noff = 4001 if (deep and wname == "whole") else 301
        d = (c[1:] - c[:-1]) % N
        for v, sym, sv in (("c", c, s29), ("dc", d, s29[1:])):
            if len(sv) < len(sym) + noff:
                continue
            for sign in (1, -1):
                z = z_resid(sym, sv, noff, sign)
                o = int(z.argmax())
                res.append((float(z[o]), wname, f"{v}{'+' if sign == 1 else '-'}s", o))
    return res


if __name__ == "__main__":
    part = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    parts = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    t0 = time.time()
    l1 = e.gen_level1(); l2 = e.gen_level2(l1)
    # control: English + keyword of 13 runes + phi(p_n) from offset 77, section-7 length
    from fingerprint import english_corpus
    rng = np.random.default_rng(23)
    key = (l1["phi(p_n)"] % N).astype(np.int64)
    n7 = len(e.secs[7])
    eng = np.array(english_corpus(15000)[1000:1000 + n7])
    kw = rng.integers(0, N, 13)
    cc = (eng + kw[np.arange(n7) % 13] + key[77:77 + n7]) % N
    z = z_resid(cc, key, 301, -1)
    print(f"control (729 runes, 13-rune keyword plus phi(p_n) from offset 77): z = {z.max():.1f} at offset {int(z.argmax())}"); sys.stdout.flush()
    best = []; count = 0

    def feed(name, raw, deep=False):
        global count
        s29 = np.asarray(raw % N).astype(np.int64)
        if np.bincount(s29[:13000], minlength=N).max() > 0.5 * 13000:
            return
        count += 1
        for zz, w, v, o in test(s29, deep):
            best.append((zz, name, w, v, o))
        if len(best) > 4000:
            best.sort(reverse=True); del best[400:]

    if part == 0:
        singles = dict(l1); singles.update(l2)
        for nm, v in singles.items():
            feed(nm, v, deep=(nm in l1))
        print(f"singles done: {count} streams  [{time.time() - t0:.0f}s]"); sys.stdout.flush()
    pairs = list(itertools.combinations(list(l1), 2))
    for j, (a, b) in enumerate(pairs):
        if j % parts != part:
            continue
        x, y = l1[a] % N, l1[b] % N
        feed(f"{a} + {b}", x + y); feed(f"{a} - {b}", x - y); feed(f"{a} * {b}", x * y)
        if j % (parts * 400) == part:
            best.sort(reverse=True)
            print(f"  pair {j}/{len(pairs)}: {count} streams, best z {best[0][0]:.2f} {best[0][1:]}  [{time.time() - t0:.0f}s]"); sys.stdout.flush()
    best.sort(reverse=True)
    print(f"\n{count} streams tested. Largest z (keyword of 13 runes: about 7 on section 7, about 100 on the whole text):")
    for zz, name, w, v, o in best[:12]:
        print(f"  z = {zz:5.2f}  {name}  window {w}  {v}  offset {o}")
