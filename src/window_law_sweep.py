"""Word-indexed key with overlapping windows.
Law A gives word w the five key elements s[5w .. 5w+4] (disjoint blocks).  Equally natural:
   E1  s[w + j]        E2  s[2w + j]      E3  s[3w + j]      E4  s[4w + j]     (j = place mod 5)
   A'  s[5w + 4 - j]   (block of law A read backwards)
   E1' s[w + 4 - j]
All keep the five-apart echo (place j and j + 5 share a key element) and give new alphabets for
every word.  Tests as in section_sweep.py (any tableau, key subtracted, key added), each section
alone and sections 7-15 as one text (section 0, word number running through), offsets 0-3000.
Usage: window_law_sweep.py control | main part parts"""
import sys, os, time
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from solved import S
from words2 import word_spans2
import section_sweep as SS
N = 29
LAWS = {"1": lambda w, j: w + j, "2": lambda w, j: 2 * w + j, "3": lambda w, j: 3 * w + j, "4": lambda w, j: 4 * w + j,
        "5": lambda w, j: 5 * w + 4 - j, "6": lambda w, j: w + 4 - j}
NAMES = {"1": "E1 s[w+j]", "2": "E2 s[2w+j]", "3": "E3 s[3w+j]", "4": "E4 s[4w+j]", "5": "A' s[5w+4-j]", "6": "E1' s[w+4-j]"}


def build(secs):
    cs = []; idx = {x: [] for x in LAWS}; w0 = 0
    for k in secs:
        c = np.array(lp.idx(S[k])); cs.append(c)
        for a, b in word_spans2(S[k]):
            j = np.arange(b - a) % 5
            for x, f in LAWS.items():
                idx[x].append(f(w0, j))
            w0 += 1
    return np.concatenate(cs), {x: np.concatenate(v) for x, v in idx.items()}, None


DATA = {k: build([k]) for k in SS.SECS}
DATA[0] = build(list(range(7, 16)))
SS.DATA = DATA
SECS = [0] + SS.SECS

if __name__ == "__main__":
    t0 = time.time(); rng = np.random.default_rng(8)
    import section_affine as SA
    st = SA.streams_all(t0)
    if sys.argv[1] == "control":
        from fingerprint import prose_corpus
        name0 = "L1 2x+1(semiprime_n)"; s0 = (np.asarray(st[name0]) % N).astype(np.int64)
        for k in (12, 0):
            c, idx, _ = DATA[k]; nr = len(c)
            eng = np.array(prose_corpus("runes", "train")[:nr]); nulls = rng.random(nr) < 0.10
            TAB = np.array([rng.permutation(N) for _ in range(N)]); saved = c.copy()
            c[:] = np.where(nulls, rng.integers(0, N, nr), TAB[s0[900 + idx["1"]], eng])
            for law in "15":
                tab, mi, pl = SS.tests(s0, c, idx[law], 2000)
                zz = (tab - np.median(tab)) / np.std(tab[tab < np.percentile(tab, 99)])
                print(f"control section {k}: key {name0} at offset 900 under law E1, any tableau, 10 % fillers; tested with law {NAMES[law]}: {zz.max():.1f} at offset {int(zz.argmax())}, next {np.sort(zz)[-2]:.1f}")
            c[:] = saved
        print(f"[{time.time() - t0:.0f}s]"); sys.exit()
    part, parts = int(sys.argv[2]), int(sys.argv[3])
    names = sorted(st)[part::parts]
    acc = SS.sweep({k: st[k] for k in names}, 3001, f"window laws 1-6 = {list(NAMES.values())}; main and one-level streams part {part}/{parts}, offsets 0-3000 (section 0 = sections 7-15 as one text)", t0, secs=SECS, laws="123456")
    print(f"[{time.time() - t0:.0f}s]")
