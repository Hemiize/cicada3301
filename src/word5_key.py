"""A key stream that is taken in blocks at every word and cycles with period five inside the word.
This is the family the five-apart echo points at: place j and place j + 5 of a word share an alphabet,
every word has its own.  Model: c = T[K(n)][p] with ANY tableau T (so a scrambled cipher alphabet is
covered) and a key value K(n) from a formula sequence, where the index n of a rune at place j of word w is
  A_W : n = W * w + (j mod 5) + o,  W = 1..7      (word w takes the block starting at W * w)
  B   : n = (rune position of the word start) + (j mod 5) + o
  C   : n = (sum of min(length, 5) over the earlier words) + (j mod 5) + o
with the words counted from the start of the section, of the clause, or of the whole unread text, and
start offsets o = 0..20.
Test without a tableau: chi-square of the table (key value, cipher rune) against independence.
For the right key each row is English under one substitution -> z in the hundreds.
Control: English in the real word layout, random tableau, key = primes, scheme A_5 per section,
10 % of the words thrown out of step.
Usage: word5_key.py [part parts]   (EXPR_NOFF must be 2000 so the sequences are long enough)"""
import sys, os, time
os.environ.setdefault("EXPR_NOFF", "2000")
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import expr_sweep as e
import lp
from solved import S
from fingerprint import prose_corpus
N = 29; NOFF = 21


def layout():
    """per rune: cipher, section, word number in section / clause / book, place, word start in section / book,
    cumulative min(L, 5) in section / book"""
    cols = {k: [] for k in ("c", "sec", "ws", "wc", "wb", "j", "ss", "sb", "ms", "mb")}
    wb = 0; sb = 0; mb = 0
    for k in range(7, 16):
        words = []; cur = []; clause = 0
        for ch in S[k]:
            if ch in lp.RUNE_IDX:
                cur.append(lp.RUNE_IDX[ch])
            elif ch in "/\n%":
                continue
            else:
                if cur:
                    words.append((cur, clause)); cur = []
                if ch == ".":
                    clause += 1
        if cur:
            words.append((cur, clause))
        ws = 0; ss = 0; ms = 0; wc = 0; lastc = -1
        for w, cl in words:
            if cl != lastc:
                wc = 0; lastc = cl
            for j, x in enumerate(w):
                for nm, v in (("c", x), ("sec", k), ("ws", ws), ("wc", wc), ("wb", wb), ("j", j), ("ss", ss), ("sb", sb), ("ms", ms), ("mb", mb)):
                    cols[nm].append(v)
            L = len(w); ws += 1; wc += 1; wb += 1; ss += L; sb += L; ms += min(L, 5); mb += min(L, 5)
    return {k: np.array(v, dtype=np.int64) for k, v in cols.items()}


def schemes(Ly):
    j5 = Ly["j"] % 5; out = []
    for W in range(1, 8):
        for cnt in ("ws", "wc", "wb"):
            out.append((f"A{W} {cnt}", W * Ly[cnt] + j5))
    out.append(("B section", Ly["ss"] + j5)); out.append(("B book", Ly["sb"] + j5))
    out.append(("C section", Ly["ms"] + j5)); out.append(("C book", Ly["mb"] + j5))
    return out


def chi_z(kv, c):
    t = np.bincount(kv * N + c, minlength=N * N).reshape(N, N).astype(float)
    t = t[t.sum(1) >= 30]
    if t.shape[0] < 4:
        return 0.0
    n = t.sum(); ex = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / n
    x = ((t - ex) ** 2 / ex).sum(); df = (t.shape[0] - 1) * (N - 1)
    return (x - df) / np.sqrt(2 * df)


def scan(c, SCH, seqs, label, t0, quiet=False):
    rows = []; nt = 0
    for si, (nm, v) in enumerate(seqs):
        v29 = v % N
        for sn, idx in SCH:
            if idx.max() + NOFF >= len(v29):
                continue
            for o in range(NOFF):
                z = chi_z(v29[idx + o], c); nt += 1
                if z > 3.5:
                    rows.append((z, nm, sn, o))
        if not quiet and si % 100 == 99:
            print(f"  {si + 1} sequences, {nt} tests, {len(rows)} above 3.5, largest {max(rows)[0] if rows else 0:.1f}  [{time.time() - t0:.0f}s]", flush=True)
    rows.sort(reverse=True)
    print(f"{label}: {nt} tests, {len(rows)} above z 3.5; largest: " + "; ".join(f"{nm} / {sn} / offset {o}: z {z:+.1f}" for z, nm, sn, o in rows[:6]), flush=True)
    return rows


if __name__ == "__main__":
    t0 = time.time(); rng = np.random.default_rng(17)
    part = int(sys.argv[1]) if len(sys.argv) > 2 else 0; parts = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    Ly = layout(); SCH = schemes(Ly); c = Ly["c"]
    l1 = e.gen_level1(); l2 = e.gen_level2(l1); seqs = list(l1.items()) + list(l2.items())
    print(f"{len(c)} runes, {len(SCH)} index schemes x {NOFF} offsets, {len(seqs)} sequences of length {len(seqs[0][1])}", flush=True)
    if part == 0:
        # control
        eng = np.array(prose_corpus("runes", "train")[:len(c)], dtype=np.int64); T = np.array([rng.permutation(N) for _ in range(N)])
        idx = 5 * Ly["ws"] + Ly["j"] % 5 + 3
        bad = rng.random(int(Ly["wb"].max()) + 1) < 0.10; idx = idx + np.where(bad[Ly["wb"]], rng.integers(1, 40, len(c)), 0)
        kv = l1["p_n"][idx] % N; cc = T[kv, eng]
        scan(cc, SCH, [(nm, v) for nm, v in seqs if nm in ("p_n", "n", "phi(n)", "sigma(n)")], "control (planted: p_n, scheme A5 ws, offset 3, random tableau, 10 % of words out of step)", t0, quiet=True)
        # null: the real runes shuffled inside each section
        cs = c.copy()
        for k in range(7, 16):
            m = Ly["sec"] == k; cs[m] = rng.permutation(cs[m])
        scan(cs, SCH, seqs[:150], "null (runes shuffled inside each section, first 150 sequences)", t0, quiet=True)
    mine = [s for i, s in enumerate(seqs) if i % parts == part]
    scan(c, SCH, mine, f"real text, part {part} of {parts}", t0)
    print(f"[{time.time() - t0:.0f}s]")
