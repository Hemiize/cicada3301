"""Deep-offset version of expr_modm.py: the 102 one-level sequences with key classes mod 28
(and mod 29 as a cross-check), every key offset 0..20,000, whole text and every section,
cipher runes (V1) and cipher differences (V3).
Usage: expr_modm_deep.py part parts [M]"""
import sys, os, time
os.environ["EXPR_NOFF"] = "20001"; os.environ["EXPR_LIM"] = "3200000"
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import expr_modm as m
e = m.e
m.NOFF = 20001

if __name__ == "__main__":
    part = int(sys.argv[1]); parts = int(sys.argv[2])
    t0 = time.time()
    l1 = e.gen_level1()
    names = sorted(l1)
    print(f"{len(names)} sequences, classes mod {m.M}, offsets 0-20,000  [{time.time() - t0:.0f}s]"); sys.stdout.flush()
    if part == 0:
        from fingerprint import english_corpus
        rng = np.random.default_rng(17)
        A = [rng.permutation(29) for _ in range(m.M)]
        key = (l1["phi(p_n)"] % m.M).astype(np.int64)
        n7 = len(e.secs[7])
        eng = np.array(english_corpus(15000)[1000:1000 + n7])
        cc = np.array([A[int(k)][int(p)] for p, k in zip(eng, key[12345:])])
        d = (cc[1:] - cc[:-1]) % 29
        f = np.bincount(cc, minlength=29).astype(float); k1 = float((f * (f - 1)).sum() / (n7 * (n7 - 1)))
        r = m.test(key, pre=[("control", cc * m.M, d * m.M, k1, 1 / 29)])
        print("control (729 runes, unrelated alphabets by phi(p_n) mod M, offset 12345):", [(round(z, 1), v, o) for z, w, v, o in r]); sys.stdout.flush()
    best = []
    for j, nm in enumerate(names):
        if j % parts != part:
            continue
        s = l1[nm]
        sm = (s % m.M).astype(np.int64)
        if len(np.unique(sm[:5000])) < 3:
            continue
        r = m.test(sm)
        if r:
            z, w, v, o = max(r)
            best.append((z, nm, w, v, o))
            print(f"  {nm}: z {z:.2f} {w} {v} offset {o}  [{time.time() - t0:.0f}s]"); sys.stdout.flush()
    best.sort(reverse=True)
    print("largest:", [(round(z, 2), nm, w, v, o) for z, nm, w, v, o in best[:6]])
