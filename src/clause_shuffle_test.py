"""Words shuffled inside each clause?  Then two words of the same clause are natural neighbours
with chance 2/m (m = words in the clause), so short clauses keep part of the English neighbour
correlation (-0.14) and long ones lose it.  Natural order: -0.14 at every m.  No order at all: 0.
Printed: lag-1 correlation and the all-pairs correlation inside clauses, by clause length, for
the unsolved text, the solved pages, Emerson (letter spelling) natural and Emerson shuffled inside
each sentence."""
import sys, os, re
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wordlen_shape import clauses, UN, SO
from words2 import plain_spell
rng = np.random.default_rng(4)


def em():
    here = os.path.dirname(os.path.abspath(__file__))
    raw = open(os.path.join(here, "..", "data", "texts", "emerson_essays1.txt"), encoding="utf-8", errors="replace").read()
    out = []
    for sent in re.split(r"[.!?]+", raw):
        ws = []
        for w in re.findall(r"[A-Za-z]+", sent):
            try:
                ws.append(len(plain_spell(w.upper())))
            except Exception:
                pass
        if ws:
            out.append(ws)
    return out


def rep(name, c):
    allw = np.array([x for cl in c for x in cl], float); mu = allw.mean(); var = allw.var()
    line = f"   {name:30s}"
    for lo, hi in ((2, 3), (4, 6), (7, 10), (11, 20), (21, 999)):
        sel = [cl for cl in c if lo <= len(cl) <= hi]
        x = np.array([cl[i] for cl in sel for i in range(len(cl) - 1)], float); y = np.array([cl[i + 1] for cl in sel for i in range(len(cl) - 1)], float)
        if len(x) < 10:
            line += f"  {lo}-{hi}: -"; continue
        r = ((x - mu) * (y - mu)).mean() / var
        line += f"  {lo}-{hi if hi < 999 else '+'}: {r:+.3f} +-{1 / np.sqrt(len(x)):.3f} ({len(sel)} clauses)"
    print(line)


if __name__ == "__main__":
    import io, contextlib
    cu = clauses(UN); cs = clauses(SO); ce = em()
    print("lag-1 correlation of word lengths inside clauses, by clause length in words")
    rep("unsolved", cu); rep("solved pages", cs); rep("Emerson natural", ce)
    rep("Emerson shuffled in sentences", [list(rng.permutation(c)) for c in ce])
    # expected for the unsolved clause-length mix under a shuffle inside clauses: Emerson words drawn into the unsolved clause shapes
    flat = [c for c in ce if len(c) >= 2]
    res = {"nat": [], "shuf": []}
    for _ in range(200):
        nat = []; sh = []
        for cl in cu:
            m = len(cl)
            while True:
                s = flat[rng.integers(len(flat))]
                if len(s) >= m:
                    break
            a = rng.integers(len(s) - m + 1); seg = s[a:a + m]; nat.append(seg); sh.append(list(rng.permutation(seg)))
        for key, cc in (("nat", nat), ("shuf", sh)):
            allw = np.array([x for cl in cc for x in cl], float); mu = allw.mean(); var = allw.var()
            sel = [cl for cl in cc if 2 <= len(cl) <= 6]
            x = np.array([cl[i] for cl in sel for i in range(len(cl) - 1)], float); y = np.array([cl[i + 1] for cl in sel for i in range(len(cl) - 1)], float)
            res[key].append(((x - mu) * (y - mu)).mean() / var)
    allw = np.array([x for cl in cu for x in cl], float); mu = allw.mean(); var = allw.var()
    sel = [cl for cl in cu if 2 <= len(cl) <= 6]
    x = np.array([cl[i] for cl in sel for i in range(len(cl) - 1)], float); y = np.array([cl[i + 1] for cl in sel for i in range(len(cl) - 1)], float)
    print(f"clauses of 2-6 words in the unsolved text ({len(sel)} clauses, {len(x)} pairs): correlation {((x - mu) * (y - mu)).mean() / var:+.3f}")
    print(f"   English pieces of the same shapes, natural order: {np.mean(res['nat']):+.3f} (sd {np.std(res['nat']):.3f}); shuffled inside the clause: {np.mean(res['shuf']):+.3f} (sd {np.std(res['shuf']):.3f})")
