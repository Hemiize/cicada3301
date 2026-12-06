"""Second pass of the enumerated-sequence test: whole unsolved text only (key running
through all sections), key offsets 0..4000 (covers a key index that started at the
beginning of the book: 2,797 runes or 3,533 runes and separators before section 7),
variants V1 (class = key value), V3 (cipher differences) and V2 (class = key value and
previous cipher rune, i.e. any rule that looks at the previous cipher rune).
Usage: expr_pass2.py part parts"""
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
NOFF = 4001
c = e.WHOLE
d = (c[1:] - c[:-1]) % N
n1, n3 = len(c), len(d)
sym1 = c * N
sym3 = d * N
sym2 = (c[1:] * N + c[:-1]) * N


def kappa(arr, m):
    f = np.bincount(arr, minlength=m).astype(np.float64); L = len(arr)
    return float((f * (f - 1)).sum() / (L * (L - 1)))


K1, K3 = kappa(c, N), kappa(d, N)


def sumsq(sym, ncell, s, noff):
    n = len(sym)
    W = win(s, n)[:noff]
    out = np.empty(len(W))
    B = max(1, 6_000_000 // max(n, ncell))
    for a in range(0, len(W), B):
        blk = W[a:a + B] + sym[None, :]
        b = len(blk)
        blk = blk + (np.arange(b, dtype=np.int64) * ncell)[:, None]
        h = np.bincount(blk.ravel(), minlength=b * ncell).reshape(b, ncell).astype(np.float64)
        out[a:a + b] = (h * h).sum(1)
    return out


Z1 = np.zeros(n1, dtype=np.int64); Z3 = np.zeros(n3, dtype=np.int64)
prev = c[:-1] * N          # class base for V2: (previous cipher rune, key value)


def test(s29, with_v2):
    res = []
    for v, sym, zero, kap, sv in (("V1", sym1, Z1, K1, s29), ("V3", sym3, Z3, K3, s29[1:])):
        n = len(sym)
        pairs = (sumsq(zero, N, sv, NOFF) - n) / 2
        co = (sumsq(sym, N * N, sv, NOFF) - n) / 2
        z = np.nan_to_num((co - pairs * kap) / np.sqrt(np.maximum(pairs, 1) * kap * (1 - kap)), nan=-9.0)
        o = int(z.argmax()); res.append((float(z[o]), v, o))
    if with_v2:
        sv = s29[1:]
        st = sumsq(sym2, N ** 3, sv, NOFF)
        sd = st.std()
        if sd > 0:
            z = (st - st.mean()) / sd
            o = int(z.argmax()); res.append((float(z[o]), "V2", o))
    return res


if __name__ == "__main__":
    part = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    parts = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    t0 = time.time()
    l1 = e.gen_level1(); l2 = e.gen_level2(l1)
    # control: whole-text-sized English under 29 unrelated alphabets, key phi(p_n) from offset 2797
    from fingerprint import english_corpus
    rng = np.random.default_rng(19)
    A = [rng.permutation(N) for _ in range(N)]
    key = (l1["phi(p_n)"] % N).astype(np.int64)
    eng = np.array(english_corpus(30000)[2000:2000 + 2000])
    cc = np.array([A[int(k)][int(p)] for p, k in zip(eng, key[2797:])])
    co = pairs = 0
    h = np.bincount(key[2797:2797 + len(cc)] * N + cc, minlength=N * N).astype(float); co = ((h * h).sum() - len(cc)) / 2
    g = np.bincount(key[2797:2797 + len(cc)], minlength=N).astype(float); pairs = ((g * g).sum() - len(cc)) / 2
    print(f"control (2,000 runes, 29 unrelated alphabets, right offset): z = {(co - pairs / N) / np.sqrt(pairs * 28 / 841):.1f}; the whole text has 6.5 times as many runes"); sys.stdout.flush()
    best = []; count = 0

    def feed(name, raw, with_v2=False):
        global count
        s29 = np.asarray(raw % N).astype(np.int64)
        if len(s29) < n1 + NOFF + 2:
            return
        if np.bincount(s29[:13000], minlength=N).max() > 0.5 * 13000:
            return
        count += 1
        for z, v, o in test(s29, with_v2):
            best.append((z, name, v, o))
        if len(best) > 4000:
            best.sort(reverse=True); del best[400:]

    # longer index range is needed: rebuild the base sequences with more terms
    singles = dict(l1); singles.update(l2)
    if part == 0:
        for nm, v in singles.items():
            feed(nm, v, with_v2=(nm in l1))
        print(f"singles done: {count} streams  [{time.time() - t0:.0f}s]"); sys.stdout.flush()
    pairs_list = list(itertools.combinations(list(l1), 2))
    for j, (a, b) in enumerate(pairs_list):
        if j % parts != part:
            continue
        x, y = l1[a] % N, l1[b] % N
        feed(f"{a} + {b}", x + y); feed(f"{a} - {b}", x - y); feed(f"{a} * {b}", x * y)
        if j % (parts * 100) == part:
            best.sort(reverse=True)
            print(f"  pair {j}/{len(pairs_list)}: {count} streams, best z {best[0][0]:.2f} {best[0][1:]}  [{time.time() - t0:.0f}s]"); sys.stdout.flush()
    best.sort(reverse=True)
    print(f"\n{count} streams tested on the whole text, offsets 0-4000. Largest z (a hit would be far above 20):")
    for z, name, v, o in best[:12]:
        print(f"  z = {z:5.2f}  {name}  {v}  offset {o}")
