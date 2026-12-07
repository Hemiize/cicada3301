"""Second decode sweep over a larger enumeration of integer sequences, in two domains:
plaintext = (+-c +- stream + t) mod 29 and plaintext = (+-(c_i - c_(i-1)) +- stream + t)
(cipher-autokey plus stream), all 29 shifts t, key offset 0..300, first 60 runes of
every unsolved section, second half may slip 0-2 key positions.
Sequences: (a) three-level compositions f(g(h(b(n)))); (b) a +- b +- c for a core set of
20 sequences; (c) h1(n) op h2(n+1) for all ordered pairs of one-level sequences;
(d) the one- and two-level sequences and their pairwise combinations (these were only
run on c before, here they also run on the differences).
Usage: expr_decode2.py part parts"""
import sys, os, time, itertools
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import expr_decode_sweep as q
sys.stdout.reconfigure(encoding="utf-8")
import lp
from solved import S

e = q.e
N = 29
need = q.NOFF + 2 * q.H + 4
WINS = []
for k in (7, 8, 9, 11, 12, 13, 14, 15):
    c = np.array(lp.idx(S[k])[:2 * q.H + 1], dtype=np.int64)
    WINS.append((f"sec {k} runes", c[:2 * q.H], True))
    WINS.append((f"sec {k} differences", (c[1:] - c[:-1]) % N, False))

if os.environ.get("DEC2_NEW"):                 # the five titled starts found on the page images instead of the section starts
    WINS = []
    for k, a0 in ((8, 119), (8, 812), (13, 1433), (14, 1468), (15, 3008)):
        c = np.array(lp.idx(S[k])[a0:a0 + 2 * q.H + 1], dtype=np.int64)
        WINS.append((f"sec {k} from {a0} runes", c[:2 * q.H], True))
        WINS.append((f"sec {k} from {a0} differences", (c[1:] - c[:-1]) % N, False))

CORE = ["n", "p_n", "phi(n)", "phi(p_n)", "sigma(n)", "tau(n)", "pi(n)", "composite_n", "prime(p_n)", "semiprime_n", "x^2(n)", "x(x+1)/2(n)",
        "digsum(n)", "nextprime(n)", "prevprime(p_n)", "gpf(n)", "rad(n)", "sopfr(n)", "squarefree_n", "phi(composite_n)"]


def streams(part, parts):
    l1 = e.gen_level1(); l2 = e.gen_level2(l1)
    j = 0
    def take():
        nonlocal j
        j += 1
        return (j - 1) % parts == part
    # (d) one- and two-level and pairs: differences only (runes were done in the first sweep)
    for nm, v in list(l1.items()) + list(l2.items()):
        if take():
            yield nm, v[:need] % N, "diff"
    names1 = list(l1)
    for a, b in itertools.combinations(names1, 2):
        if take():
            x, y = l1[a][:need] % N, l1[b][:need] % N
            yield f"{a} + {b}", x + y, "diff"; yield f"{a} - {b}", x - y, "diff"; yield f"{a} * {b}", x * y, "diff"
    # (a) three-level compositions
    for nm, v in l2.items():
        for f in e.U:
            if take():
                w, ok = e.apply(f, v[:need])
                if ok.all():
                    yield f"{f}({nm})", w % N, "both"
    # (b) core triples
    core = [c for c in CORE if c in l1]
    for a, b, c3 in itertools.combinations(core, 3):
        if take():
            x, y, z = l1[a][:need] % N, l1[b][:need] % N, l1[c3][:need] % N
            for s1, s2 in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                yield f"{a} {'+' if s1 > 0 else '-'} {b} {'+' if s2 > 0 else '-'} {c3}", x + s1 * y + s2 * z, "both"
    # (c) pairs with an index shift of one
    for a in names1:
        for b in names1:
            if take():
                x, y = l1[a][:need] % N, l1[b][1:need + 1] % N
                yield f"{a} + {b}[n+1]", x + y, "both"; yield f"{a} - {b}[n+1]", x - y, "both"; yield f"{a} * {b}[n+1]", x * y, "both"


if __name__ == "__main__":
    part = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    parts = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    t0 = time.time()
    best = {w: (-1e9, "") for w, _, _ in WINS}
    buf = {"both": ([], []), "diff": ([], [])}
    count = 0

    def flush(kind):
        global count
        names, rows = buf[kind]
        if not rows:
            return
        K = np.stack(rows)
        for w, c, is_rune in WINS:
            if kind == "diff" and is_rune:
                continue
            sc, b, d = q.score_batch(K, c)
            if sc > best[w][0]:
                best[w] = (sc, f"{names[b]}  {d}")
        count += len(rows)
        buf[kind] = ([], [])

    last = time.time()
    for name, raw, kind in streams(part, parts):
        s29 = np.asarray(raw % N).astype(np.int64)
        if len(s29) < need or np.bincount(s29, minlength=N).max() > 0.2 * need:
            continue
        buf[kind][0].append(name); buf[kind][1].append(s29)
        if len(buf[kind][1]) >= 48:
            flush(kind)
            if time.time() - last > 300:
                last = time.time()
                bb = max(best.values())
                print(f"  {count} streams, best {bb[0]:.1f} {bb[1][:110]}  [{time.time() - t0:.0f}s]"); sys.stdout.flush()
    flush("both"); flush("diff")
    print(f"\n{count} streams. Best per window (English about -151 +- 12, a hit about -170 or better):")
    for w, _, _ in WINS:
        print(f"  {w:22s}: {best[w][0]:7.1f}  {best[w][1][:170]}")
