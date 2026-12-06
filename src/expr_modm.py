"""Class test with key classes mod M instead of mod 29 (default M = 28).
The cipher differences are almost never 0, as if the encoder stepped 1..28 runes forward:
a system on 28 values (the order of the multiplicative group mod 29, the totient of 29).
If the step is chosen by plaintext rune and key value mod 28, all positions with the same
key value mod 28 share one substitution, whatever the alphabets are.
V1: cipher runes by class, V3: cipher differences by class.  Offsets 0..300, whole text
and every section.  Usage: expr_modm.py part parts [M]"""
import sys, os, time, itertools
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
_argv = sys.argv; sys.argv = ["x"]
import expr_sweep as e
sys.argv = _argv
sys.stdout.reconfigure(encoding="utf-8")

N = 29
M = int(sys.argv[3]) if len(sys.argv) > 3 else 28
NOFF = 301
PRE = []
for wname, c in e.WINDOWS:
    d = (c[1:] - c[:-1]) % N
    kap = []
    for arr in (c, d):
        f = np.bincount(arr, minlength=N).astype(np.float64); m = len(arr)
        kap.append(float((f * (f - 1)).sum() / (m * (m - 1))))
    PRE.append((wname, c * M, d * M, kap[0], kap[1]))
ZERO = {}
for _, c in e.WINDOWS:
    ZERO[len(c)] = np.zeros(len(c), dtype=np.int64); ZERO[len(c) - 1] = np.zeros(len(c) - 1, dtype=np.int64)


def test(sm, pre=PRE):
    res = []
    for wname, s1, s3, k1, k3 in pre:
        for v, sym, kap in (("V1", s1, k1), ("V3", s3, k3)):
            n = len(sym)
            sv = sm if v == "V1" else sm[1:]
            if len(sv) < n + NOFF:
                continue
            cls = e.stat_all(ZERO[n], M, sv, NOFF)
            pairs = (cls - n) / 2
            co = (e.stat_all(sym, N * M, sv, NOFF) - n) / 2
            z = (co - pairs * kap) / np.sqrt(pairs * kap * (1 - kap))
            o = int(z.argmax())
            res.append((float(z[o]), wname, v, o))
    return res


if __name__ == "__main__":
    part = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    parts = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    t0 = time.time()
    l1 = e.gen_level1(); l2 = e.gen_level2(l1)
    from fingerprint import english_corpus
    rng = np.random.default_rng(17)
    A = [rng.permutation(N) for _ in range(M)]
    key = (l1["phi(p_n)"] % M).astype(np.int64)
    n7 = len(e.secs[7])
    eng = np.array(english_corpus(15000)[1000:1000 + n7])
    cc = np.array([A[int(k)][int(p)] for p, k in zip(eng, key[77:])])
    ZERO.setdefault(len(cc), np.zeros(len(cc), dtype=np.int64)); ZERO.setdefault(len(cc) - 1, np.zeros(len(cc) - 1, dtype=np.int64))
    r = test(key, [("control", cc * M, ((cc[1:] - cc[:-1]) % N) * M, 1 / N, 1 / N)])
    print(f"M = {M}; control (729 runes, {M} unrelated alphabets, phi(p_n) mod {M} from offset 77):", r); sys.stdout.flush()
    best = []; count = 0

    def feed(name, raw):
        global count
        sm = np.asarray(raw % M).astype(np.int64)
        if np.bincount(sm[:13000], minlength=M).max() > 0.5 * 13000:
            return
        count += 1
        for z, w, v, o in test(sm):
            best.append((z, name, w, v, o))
        if len(best) > 4000:
            best.sort(reverse=True); del best[400:]

    if part == 0:
        singles = dict(l1); singles.update(l2)
        for nm, v in singles.items():
            feed(nm, v)
        print(f"singles done: {count} streams  [{time.time() - t0:.0f}s]"); sys.stdout.flush()
    pairs = list(itertools.combinations(list(l1), 2))
    for j, (a, b) in enumerate(pairs):
        if j % parts != part:
            continue
        x, y = l1[a] % M, l1[b] % M
        feed(f"{a} + {b}", x + y); feed(f"{a} - {b}", x - y); feed(f"{a} * {b}", x * y)
        if j % (parts * 400) == part:
            best.sort(reverse=True)
            print(f"  pair {j}/{len(pairs)}: {count} streams, best z {best[0][0]:.2f} {best[0][1:]}  [{time.time() - t0:.0f}s]"); sys.stdout.flush()
    best.sort(reverse=True)
    print(f"\n{count} streams tested. Largest z:")
    for z, name, w, v, o in best[:15]:
        print(f"  z = {z:5.2f}  {name}  window {w}  {v}  offset {o}")
