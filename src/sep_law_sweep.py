"""Key streams whose index also advances on the separators.
A program that walks through the text character by character and takes one key element per
character, but only changes the runes, gives a key index
   W   runes before + word breaks and sentence ends before        (space or full stop = 1 character)
   V   runes before + word breaks + 2 x sentence ends             (full stop + space)
   X   like W, plus one for every line end                        (encryption after the layout)
None of the earlier index laws (R, A, B, C, D) advances on separators.
Tests as in section_sweep.py (any tableau; key subtracted; key added), each section alone and
sections 7-15 as one text (section 0), offsets 0-3000.
Usage: sep_law_sweep.py control | main part parts | expr2 part parts [noff]"""
import sys, os, time
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from solved import S
import section_sweep as SS
N = 29


def laws_of(texts):
    """texts: list of section texts read as one text.  Returns cipher array and the three index laws."""
    c = []; W = []; V = []; X = []
    r = wb = st = lb = 0; seen = False
    for t in texts:
        prev_sep = True
        for ch in t:
            if ch in lp.RUNE_IDX:
                c.append(lp.RUNE_IDX[ch]); W.append(r + wb + st); V.append(r + wb + 2 * st); X.append(r + wb + st + lb)
                r += 1; seen = True
            elif not seen:
                continue
            elif ch == "-":
                wb += 1
            elif ch == ".":
                st += 1
            elif ch == "/":
                lb += 1
    return np.array(c), {"W": np.array(W), "V": np.array(V), "X": np.array(X)}


DATA = {k: laws_of([S[k]]) + (None,) for k in SS.SECS}
DATA[0] = laws_of([S[k] for k in range(7, 16)]) + (None,)
for k in SS.SECS:
    assert (DATA[k][0] == SS.DATA[k][0]).all()
SS.DATA = DATA
SECS = [0] + SS.SECS

if __name__ == "__main__":
    mode = sys.argv[1]; t0 = time.time(); rng = np.random.default_rng(21)
    import section_affine as SA
    st = SA.streams_all(t0)
    if mode == "control":
        from fingerprint import prose_corpus
        name0 = "L1 2x+1(semiprime_n)"
        s0 = (np.asarray(st[name0]) % N).astype(np.int64)
        for k in (12, 0):
            c, idx, _ = DATA[k]; nr = len(c)
            eng = np.array(prose_corpus("runes", "train")[:nr]); nulls = rng.random(nr) < 0.10
            saved = c.copy()
            for law in "WX":
                key = s0[900 + idx[law]]
                TAB = np.array([rng.permutation(N) for _ in range(N)])
                c[:] = np.where(nulls, rng.integers(0, N, nr), TAB[key, eng])
                for test_law in ("W", "V", "X"):
                    tab, mi, pl = SS.tests(s0, c, idx[test_law], 2000)
                    zz = (tab - np.median(tab)) / np.std(tab[tab < np.percentile(tab, 99)])
                    print(f"control section {k}, {name0} at offset 900 under law {law}, any tableau, 10 % fillers; tested with law {test_law}: {zz.max():.1f} at offset {int(zz.argmax())}, next {np.sort(zz)[-2]:.1f}")
            c[:] = saved
        print(f"[{time.time() - t0:.0f}s]"); sys.exit()
    part, parts = int(sys.argv[2]), int(sys.argv[3])
    if mode == "deep":
        import shift_sweep as ss0
        names = sorted(k for k in ss0.STREAMS if len(st[k]) >= 30000)[part::parts]
        print(f"{len(names)} streams of length >= 30,000: {names}"); sys.stdout.flush()
        SS.sweep({k: st[k] for k in names}, 20001, f"separator laws W, V, X; long main streams part {part}/{parts}, offsets 0-20000", t0, secs=SECS, laws="WVX")
    elif mode == "main":
        names = sorted(st)[part::parts]
        SS.sweep({k: st[k] for k in names}, 3001, f"separator laws W, V, X; main and one-level streams part {part}/{parts}, offsets 0-3000 (section 0 = sections 7-15 as one text)", t0, secs=SECS, laws="WVX")
    else:
        os.environ["EXPR_NOFF"] = "9001"; os.environ["EXPR_LIM"] = "3200000"
        _argv = sys.argv; sys.argv = ["x"]
        import expr_sweep as e
        sys.argv = _argv
        l2 = e.gen_level2(e.gen_level1())
        names = sorted(l2)[part::parts]
        noff = int(sys.argv[4]) if len(sys.argv) > 4 else 301
        SS.sweep({k: l2[k] for k in names}, noff, f"separator laws W, V, X; two-level sequences part {part}/{parts}, offsets 0-{noff - 1}", t0, secs=SECS, laws="WVX")
    print(f"[{time.time() - t0:.0f}s]")
