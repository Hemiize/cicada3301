"""One key value per WORD from a formula sequence, any alphabet per (key value, place in the word).
Model: c = T[K(w + o)][j mod 5][p] or T[K(w + o)][j][p] with any tableau T: the key value of the word picks
a set of alphabets, the place in the word picks one of the set.  Earlier tests of a per-word key only
covered a shift or an affine map.  Words counted per section, per clause, through the whole text; the key
may also be indexed by the rune position of the word start, the word length added, or run over clauses.
Test: chi-square of (class, cipher rune) with class = (key value mod 29, place class); rows under 30 dropped.
Control: English in the real layout, random tableau, K = primes, word count per section, offset 3."""
import sys, os, time, itertools
os.environ.setdefault("EXPR_NOFF", "2000")
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import word5_key as W5
e = W5.e
N = 29; NOFF = 12


def chi_z(cls, c, ncls):
    t = np.bincount(cls * N + c, minlength=ncls * N).reshape(ncls, N).astype(float)
    t = t[t.sum(1) >= 30]
    if t.shape[0] < 6:
        return 0.0
    n = t.sum(); ex = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / n
    x = ((t - ex) ** 2 / ex).sum(); df = (t.shape[0] - 1) * (N - 1)
    return (x - df) / np.sqrt(2 * df)


def schemes(Ly):
    j5 = Ly["j"] % 5; j8 = np.minimum(Ly["j"], 7)
    # word length per rune
    out = []
    for cnt in ("ws", "wc", "wb", "ss", "sb"):
        for pn, pl, npl in (("place mod 5", j5, 5), ("place", j8, 8), ("none", np.zeros(len(j5), dtype=np.int64), 1)):
            if pn == "none" and cnt in ("ss", "sb"):
                continue
            out.append((f"{cnt} / {pn}", Ly[cnt], pl, npl))
    return out


def scan(c, SCH, seqs, label, t0):
    rows = []; nt = 0
    for nm, v in seqs:
        v29 = v % N
        for sn, idx, pl, npl in SCH:
            for o in range(NOFF):
                z = chi_z(v29[idx + o] * npl + pl, c, N * npl); nt += 1
                if z > 3.5:
                    rows.append((z, nm, sn, o))
    rows.sort(reverse=True)
    print(f"{label}: {nt} tests, {len(rows)} above z 3.5; largest: " + "; ".join(f"{nm} / {sn} / offset {o}: z {z:+.1f}" for z, nm, sn, o in rows[:6]) + f"  [{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    t0 = time.time(); rng = np.random.default_rng(19)
    part = int(sys.argv[1]) if len(sys.argv) > 2 else 0; parts = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    Ly = W5.layout(); SCH = schemes(Ly); c = Ly["c"]
    l1 = e.gen_level1(); l2 = e.gen_level2(l1); seqs = list(l1.items()) + list(l2.items()); names = list(l1)
    pairs = []
    for a, b in itertools.combinations(names, 2):
        x, y = l1[a] % N, l1[b] % N
        pairs += [(f"{a} + {b}", x + y), (f"{a} - {b}", x - y + N), (f"{a} * {b}", x * y)]
    allseq = seqs + pairs
    print(f"{len(c)} runes, {len(SCH)} schemes x {NOFF} offsets, {len(allseq)} sequences", flush=True)
    if part == 0:
        from fingerprint import prose_corpus
        eng = np.array(prose_corpus("runes", "train")[:len(c)], dtype=np.int64); T = np.array([[rng.permutation(N) for _ in range(5)] for _ in range(N)])
        kv = l1["p_n"][Ly["ws"] + 3] % N; cc = T[kv, Ly["j"] % 5, eng]
        scan(cc, SCH, [(nm, v) for nm, v in seqs if nm in ("p_n", "n", "phi(n)")], "control (planted: p_n per word, section count, offset 3, random alphabets per key value and place mod 5)", t0)
        cs = c.copy()
        for k in range(7, 16):
            m = Ly["sec"] == k; cs[m] = rng.permutation(cs[m])
        scan(cs, SCH, seqs[:300], "null (runes shuffled inside each section, first 300 sequences)", t0)
    scan(c, SCH, [s for i, s in enumerate(allseq) if i % parts == part], f"real text, part {part} of {parts}", t0)
