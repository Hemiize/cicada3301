"""Key-stream sweeps with index laws that depend on the parity of the cipher word's index sum.
Lead (echo_covariates.py): the five-apart echo sits in the words with an even index sum.  If only
those words reuse their key five apart, the key index of a rune is not the one the laws A, B, C
of word_key_sweep.py assume, and every earlier word-indexed sweep was out of step after the first
odd word.  Laws here (w = word, j = place, base = key elements used by the words before):
  P1  even word: base + (j mod 5), takes 5        odd word: base + j, takes its length
  P2  even word: base + (j mod 5), takes min(length, 5)   odd word: base + j, takes its length
  P3  even word: base + (j mod 5), takes its length       odd word: base + j, takes its length
  Q1, Q2, Q3: the same with even and odd exchanged (in case the roles are the other way round)
each counted inside the section ('sec') or through sections 7-15 ('all').
Tableau-free test as in word_key_sweep.py.  Usage: word_key_parity.py main | expr2 part parts"""
import sys, os, time
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from solved import S
from words2 import word_spans2
import word_key_sweep as W
N = 29


def parity_laws():
    idx = {f"{p}{v} {s}": [] for p in "PQ" for v in "123" for s in ("sec", "all")}
    tot = {k: 0 for k in idx}
    for k in range(7, 16):
        c = np.array(lp.idx(S[k]))
        for key in idx:
            if key.endswith("sec"): tot[key] = 0
        for (a, b) in word_spans2(S[k]):
            Lw = b - a; even = int(c[a:b].sum()) % 2 == 0; j = np.arange(Lw)
            for key in idx:
                cyc = even if key[0] == "P" else not even
                v = key[1]
                if cyc:
                    idx[key].append(tot[key] + j % 5); tot[key] += 5 if v == "1" else (min(Lw, 5) if v == "2" else Lw)
                else:
                    idx[key].append(tot[key] + j); tot[key] += Lw
    return {k: np.concatenate(v) for k, v in idx.items()}


PL = parity_laws()
if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "main"
    t0 = time.time(); rng = np.random.default_rng(17)
    os.environ["EXPR_NOFF"] = "9001"; os.environ["EXPR_LIM"] = "3200000"
    _argv = sys.argv; sys.argv = ["x"]
    import expr_sweep as e
    sys.argv = _argv
    l1 = e.gen_level1()
    W.LAWS.clear(); W.LAWS.update(PL)
    print("laws:", ", ".join(f"{k} (max index {int(v.max())})" for k, v in PL.items()))
    # control: English on the real word pattern under law P1 sec, 29 random alphabets, key = a level-1 stream at offset 777
    from fingerprint import prose_corpus
    eng = np.array(prose_corpus("runes", "train")[:W.NR]); TAB = np.array([rng.permutation(N) for _ in range(N)])
    name0 = list(l1)[3]; s0 = (np.asarray(l1[name0]) % N).astype(np.int64)
    saved = W.C.copy()
    W.C[:] = TAB[s0[777 + PL["P1 sec"]], eng]; W.COL[:] = np.bincount(W.C, minlength=N)
    z = W.chi_offsets(s0, PL["P1 sec"], 1500); zA = W.chi_offsets(s0, PL["P3 sec"], 1500)
    print(f"control ({name0}, law P1 sec, offset 777): z = {z.max():.1f} at offset {int(z.argmax())}; other offsets at most {np.sort(z)[-2]:.2f}; the same text read with law P3 sec: {zA.max():.2f}")
    W.C[:] = saved; W.COL[:] = np.bincount(W.C, minlength=N)
    if mode == "main":
        import shift_sweep as ss
        import shift_sweep3 as s3
        funcs, _ = s3.build()
        streams = dict(ss.STREAMS); streams.update({k: np.asarray(v) for k, v in funcs.items()})
        print(f"{len(streams)} main streams  [{time.time() - t0:.0f}s]"); sys.stdout.flush()
        W.sweep(streams, 3001, "main streams, offsets 0-3000", t0)
        W.sweep(l1, 3001, "one-level sequences, offsets 0-3000", t0)
    else:
        part, parts = int(sys.argv[2]), int(sys.argv[3])
        l2 = e.gen_level2(l1); names = sorted(l2)[part::parts]
        W.sweep({k: l2[k] for k in names}, 301, f"two-level sequences part {part}/{parts}, offsets 0-300", t0)
    print(f"[{time.time() - t0:.0f}s]")
