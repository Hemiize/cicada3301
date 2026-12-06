"""Key streams tested on ONE SECTION at a time.
Every solved section of the book has its own key.  The sweeps of round 12 pooled sections 7-15
in one table; a key that belongs to a single section is diluted about nine times there.
Here each of the sections 7, 8, 9, 11-15 is tested alone (section 10 has 9 runes).
Index laws inside the section:
  R  rune number                     A  5 * word + (place mod 5)
  B  runes before the word + (place mod 5)      C  like A, no key element skipped for short words
  D  one key value per word, place class (place mod 5) kept apart
Tests per offset:
  tab    any tableau: chi-square of the table 'key value x rune'
  minus  added key:   chi-square of (rune - key) mod 29 against flat
  plus   added key:   chi-square of (rune + key) mod 29 against flat
Every (section, law, test) cell is standardised with its own mean and spread over all streams
and offsets, so sparse tables need no theory.  A hit is far above 8.
Usage: section_sweep.py main | expr2 part parts"""
import sys, os, time
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
from words2 import word_spans2
N = 29
SECS = [7, 8, 9, 11, 12, 13, 14, 15]


def build():
    out = {}
    for k in SECS:
        c = np.array(lp.idx(S[k]))
        idx = {x: [] for x in "RABCD"}; place = []
        comp = 0
        for w, (a, b) in enumerate(word_spans2(S[k])):
            j = np.arange(b - a) % 5
            idx["R"].append(np.arange(a, b)); idx["A"].append(5 * w + j); idx["B"].append(a + j)
            idx["C"].append(comp + j); idx["D"].append(np.full(b - a, w)); place.append(j)
            comp += min(b - a, 5)
        out[k] = (c, {x: np.concatenate(v) for x, v in idx.items()}, np.concatenate(place))
        assert len(out[k][1]["R"]) == len(c)
    return out


DATA = build()


def tests(s, c, n, noff, place=None, B=200):
    """z-like raw scores for offsets 0..noff-1: tab, minus, plus."""
    nr = len(c); col = np.bincount(c, minlength=N).astype(float)
    R = N if place is None else 5 * N
    tab = np.empty(noff); mi = np.empty(noff); pl = np.empty(noff)
    for a in range(0, noff, B):
        o = np.arange(a, min(a + B, noff)); nb = len(o)
        key = s[o[:, None] + n[None, :]]
        rowv = key if place is None else key + N * place[None, :]
        flat = (np.arange(nb) * (R * N))[:, None] + rowv * N + c[None, :]
        t = np.bincount(flat.ravel(), minlength=nb * R * N).reshape(nb, R, N).astype(float)
        row = t.sum(2, keepdims=True); e = row * col[None, None, :] / nr
        with np.errstate(divide="ignore", invalid="ignore"):
            x = np.where(e > 0, (t - e) ** 2 / e, 0).sum((1, 2))
        df = ((row[:, :, 0] > 0).sum(1) - 1) * (N - 1)
        tab[a:a + nb] = (x - df) / np.sqrt(2 * np.maximum(df, 1))
        base = (np.arange(nb) * N)[:, None]
        for arr, d in ((mi, (c[None, :] - key) % N), (pl, (c[None, :] + key) % N)):
            h = np.bincount((base + d).ravel(), minlength=nb * N).reshape(nb, N).astype(float)
            arr[a:a + nb] = (((h - nr / N) ** 2) / (nr / N)).sum(1)
    return tab, mi, pl


class Acc:
    def __init__(self):
        self.n = {}; self.s = {}; self.q = {}; self.best = {}

    def add(self, cell, z, name):
        self.n[cell] = self.n.get(cell, 0) + len(z)
        self.s[cell] = self.s.get(cell, 0.0) + float(z.sum())
        self.q[cell] = self.q.get(cell, 0.0) + float((z * z).sum())
        o = int(z.argmax()); b = self.best.setdefault(cell, [])
        b.append((float(z[o]), name, o))
        if len(b) > 60:
            b.sort(reverse=True); del b[12:]

    def report(self, label):
        rows = []
        for cell, b in self.best.items():
            m = self.s[cell] / self.n[cell]; sd = np.sqrt(max(self.q[cell] / self.n[cell] - m * m, 1e-12))
            for z, name, o in b:
                rows.append(((z - m) / sd, cell, name, o, self.n[cell]))
        rows.sort(reverse=True)
        tot = sum(self.n.values())
        print(f"{label}: {tot:,} tests in {len(self.best)} cells; largest standardised scores:")
        for z, cell, name, o, n in rows[:12]:
            print(f"   {z:6.2f}  section {cell[0]:2d} law {cell[1]} test {cell[2]:5s}  {name}  offset {o}")
        sys.stdout.flush()


def sweep(streams, noff, label, t0, acc=None, secs=SECS, laws="RABCD"):
    acc = acc or Acc()
    for i, (name, s) in enumerate(streams.items()):
        s = (np.asarray(s) % N).astype(np.int64)
        for k in secs:
            c, idx, place = DATA[k]
            for law, n in idx.items():
                if law not in laws:
                    continue
                m = min(noff, len(s) - int(n.max()) - 1)
                if m < 1:
                    continue
                tab, mi, pl = tests(s, c, n, m, place if law == "D" else None)
                acc.add((k, law, "tab"), tab, name)
                acc.add((k, law, "minus"), mi, name); acc.add((k, law, "plus"), pl, name)
        if (i + 1) % 25 == 0:
            print(f"  {i + 1} / {len(streams)} streams  [{time.time() - t0:.0f}s]"); sys.stdout.flush()
    acc.report(label)
    return acc


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "main"
    t0 = time.time()
    rng = np.random.default_rng(11)
    os.environ["EXPR_NOFF"] = "9001"; os.environ["EXPR_LIM"] = "3200000"
    _argv = sys.argv; sys.argv = ["x"]
    import expr_sweep as e
    sys.argv = _argv
    l1 = e.gen_level1()
    if mode == "control":
        # English on the real word pattern of section 12 (1,021 runes), 10 % nulls, key = a stream at offset 777
        from fingerprint import prose_corpus
        names = list(l1)[:12]
        for law, kind in (("A", "tab"), ("R", "tab"), ("D", "tab"), ("A", "minus"), ("R", "minus")):
            c, idx, place = DATA[12]; nr = len(c)
            eng = np.array(prose_corpus("runes", "train")[:nr]); nulls = rng.random(nr) < 0.10
            s0 = (np.asarray(l1[names[3]]) % N).astype(np.int64)
            key = s0[777 + idx[law]]
            if kind == "tab":
                if law == "D":
                    TAB = np.array([[rng.permutation(N) for _ in range(N)] for _ in range(5)])
                    enc = TAB[place, key, eng]
                else:
                    TAB = np.array([rng.permutation(N) for _ in range(N)]); enc = TAB[key, eng]
            else:
                enc = (eng + key) % N
            saved = c.copy(); c[:] = np.where(nulls, rng.integers(0, N, nr), enc)
            acc = sweep({k: l1[k] for k in names}, 1500, f"control, law {law}, {kind}, planted {names[3]} at offset 777 in section 12", t0, secs=[12])
            c[:] = saved
    elif mode == "text":
        # Emerson's Essays word by word: one key value per cipher word (law D), every word offset, each section alone
        from words2 import text_words, rune_spell
        TW = text_words(os.path.join(os.path.dirname(__file__), "..", "data", "texts", "emerson_essays1.txt"))
        PR = np.array(lp.PRIME)
        ws = [np.array(rune_spell(w)) for w in TW]; ws = [w for w in ws if len(w)]
        feats = {"rune sum": [int(w.sum()) for w in ws], "prime sum": [int(PR[w].sum()) for w in ws],
                 "first rune": [int(w[0]) for w in ws], "last rune": [int(w[-1]) for w in ws], "length": [len(w) for w in ws],
                 "running prime sum": list(np.cumsum([int(PR[w].sum()) for w in ws]) % N), "running rune sum": list(np.cumsum([int(w.sum()) for w in ws]) % N)}
        print(f"{len(ws)} key words  [{time.time() - t0:.0f}s]"); sys.stdout.flush()
        sweep({"Emerson " + k: np.array(v) for k, v in feats.items()}, len(ws), "Emerson word values, one per cipher word, every offset", t0, laws="D")
    elif mode == "main":
        import shift_sweep as ss
        import shift_sweep3 as s3
        funcs, _ = s3.build()
        streams = dict(ss.STREAMS); streams.update({k: np.asarray(v) for k, v in funcs.items()})
        streams.update({"L1 " + k: v for k, v in l1.items()})
        print(f"{len(streams)} streams (main and one-level), offsets 0-3000  [{time.time() - t0:.0f}s]"); sys.stdout.flush()
        sweep(streams, 3001, "main and one-level streams, offsets 0-3000", t0)
    else:
        part, parts = int(sys.argv[2]), int(sys.argv[3])
        l2 = e.gen_level2(l1)
        names = sorted(l2)[part::parts]
        noff = int(sys.argv[4]) if len(sys.argv) > 4 else 301
        sweep({k: l2[k] for k in names}, noff, f"two-level sequences part {part}/{parts}, offsets 0-{noff - 1}", t0)
    print(f"[{time.time() - t0:.0f}s]")
