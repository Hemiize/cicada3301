"""Cryptogram search on a stretch of even-sum words that seem to share their alphabets.
Model: the words of the stretch use the same five substitution alphabets, chosen by place in the word mod 5
(what the five-apart echo shows inside every even-sum word).  Each alphabet is a one-to-one map.
Search: beam search over the words in the order given; candidates are English words of the right number of
runes (rune spelling as on the read pages), scored by log frequency; an assignment must keep all five maps
one-to-one.  Usage: stretch_solver.py WORD,WORD,...  [beam]   (word numbers of CK.layout(), in search order)
Control mode: stretch_solver.py control  -> plants English sentences under five random alphabets and reports
how often the true words are recovered, and what random (unrelated) words give.
Output: printed; main() writes stretch_solver_<first word>.txt"""
import sys, os, math, re
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
from words2 import rune_spell

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = 29


def load_dict(maxw=120000, strict=True):
    """English words in rune spelling with log frequency.  strict: only words that occur in the literary
    texts of the project (Emerson, King James, Mabinogion, Blake, Liber AL, the read pages), which removes
    web junk from the frequency list."""
    lit = set()
    if strict:
        srcs = ["data/texts/emerson_essays1.txt", "downloads/mabinogion/pg5160.txt", "downloads/kjv_bible/pg10.txt", "data/lp_translation.txt", "data/texts/liber_al_clean.txt"]
        for d in ("blake_marriage", "blake_songs"):
            pth = os.path.join(ROOT, "downloads", d)
            if os.path.isdir(pth):
                srcs += ["downloads/" + d + "/" + f for f in os.listdir(pth) if f.endswith(".txt")]
        for sname in srcs:
            pth = os.path.join(ROOT, sname)
            if os.path.exists(pth):
                lit |= set(re.findall(r"[A-Z]+", open(pth, encoding="utf-8", errors="ignore").read().upper()))
    D = {}; tot = 0
    with open(os.path.join(ROOT, "downloads", "wordfreq", "count_1w.txt"), encoding="utf-8", errors="ignore") as f:
        for i, line in enumerate(f):
            if i >= maxw: break
            x, cnt = line.split()[:2]; x = x.upper()
            if not x.isalpha(): continue
            if strict and x not in lit: continue
            if len(x) == 1 and x not in ("A", "I", "O"): continue
            try:
                y = tuple(rune_spell(x))
            except Exception:
                continue
            cnt = float(cnt)
            if y not in D or D[y][1] < cnt: D[y] = (x, cnt)
            tot += cnt
    bylen = {}
    for y, (x, cnt) in D.items():
        bylen.setdefault(len(y), []).append((math.log(cnt / tot), x, y))
    for l in bylen: bylen[l].sort(reverse=True)
    return bylen


def solve(ciphers, bylen, beam=20000, topn=25, cap=8000, perstate=400):
    """ciphers: list of tuples of rune indices.  returns list of (score, words, maps)"""
    states = [(0.0, (), np.full((5, N), -1, dtype=np.int8))]
    for ci, cw in enumerate(ciphers):
        l = len(cw); cands = bylen.get(l, [])[:cap]
        if not cands: return []
        Y = np.array([y for _, _, y in cands], dtype=np.int8); LG = np.array([q[0] for q in cands]); X = [q[1] for q in cands]
        cls = [j % 5 for j in range(l)]
        # the word's own pattern: same class and same cipher rune <=> same plain rune
        keep = np.ones(len(Y), bool)
        for j1 in range(l):
            for j2 in range(j1 + 1, l):
                if cls[j1] == cls[j2]:
                    keep &= (Y[:, j1] == Y[:, j2]) == (cw[j1] == cw[j2])
        Y = Y[keep]; LG = LG[keep]; X = [x for x, k in zip(X, keep) if k]
        if len(Y) == 0: return []
        new = []
        for sc, ws, M in states:
            ok = np.ones(len(Y), bool)
            for j in range(l):
                k = cls[j]; a = M[k, cw[j]]
                if a >= 0:
                    ok &= Y[:, j] == a
                else:
                    used = M[k][M[k] >= 0]
                    if len(used): ok &= ~np.isin(Y[:, j], used)
            idx = np.where(ok)[0][:perstate]                      # candidates are sorted by frequency
            for i in idx:
                new.append((sc + LG[i], ws, M, i))
        if not new: return []
        new.sort(key=lambda s: -s[0]); new = new[:beam]; states = []
        for sc, ws, M, i in new:
            M2 = M.copy()
            for j in range(l): M2[cls[j], cw[j]] = Y[i, j]
            states.append((sc, ws + (X[i],), M2))
    return states[:topn]


if __name__ == "__main__":
    Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
    wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]
    bylen = load_dict()
    if sys.argv[1] == "control":
        rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 1)
        raw = open(os.path.join(ROOT, "data", "texts", "emerson_essays1.txt"), encoding="utf-8", errors="ignore").read()
        raw = raw[raw.find("*** START"):raw.find("*** END")].upper(); EW = re.findall(r"[A-Z]+", raw)
        lens = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [5, 3, 2, 8, 4, 2, 4, 3, 3, 7, 9]
        for t in range(6):
            # take running words from Emerson that have the wanted rune lengths, in a window
            s0 = int(rng.integers(1000, len(EW) - 5000)); words = []; pool = EW[s0:s0 + 4000]; used = set()
            for l in lens:
                for i, x in enumerate(pool):
                    if i in used: continue
                    try: y = rune_spell(x)
                    except Exception: continue
                    if len(y) == l and tuple(y) in {q[2] for q in bylen.get(l, [])}:
                        words.append((x, y)); used.add(i); break
            if len(words) < len(lens): continue
            A = [rng.permutation(N) for _ in range(5)]
            words.sort(key=lambda q: -len(q[1]))
            ciph = [tuple(int(A[j % 5][p]) for j, p in enumerate(y)) for x, y in words]
            res = solve(ciph, bylen, beam=int(sys.argv[4]) if len(sys.argv) > 4 else 5000)
            truth = [x for x, y in words]
            best = res[0] if res else None
            hit = sum(a == b for a, b in zip(best[1], truth)) if best else 0
            rank = next((i + 1 for i, r in enumerate(res) if list(r[1]) == truth), None)
            print(f"control {t + 1}: truth {' '.join(truth)}\n    best {' '.join(best[1]) if best else '-'}  ({hit} of {len(truth)} words right; truth at rank {rank}; {len(res)} solutions kept)", flush=True)
            # unrelated: every word under its own alphabets
            ciph2 = []
            for x, y in words:
                B = [rng.permutation(N) for _ in range(5)]; ciph2.append(tuple(int(B[j % 5][p]) for j, p in enumerate(y)))
            res2 = solve(ciph2, bylen, beam=2000)
            print(f"    same words under unrelated alphabets: {'no consistent reading' if not res2 else 'best score %.1f against %.1f for the shared case: %s' % (res2[0][0], best[0] if best else float('nan'), ' '.join(res2[0][1]))}", flush=True)
        sys.exit()
    ids = [int(x) for x in sys.argv[1].split(",")]; beam = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
    ciph = [tuple(int(x) for x in c[first[t]:first[t] + L[t]]) for t in ids]
    out = open(os.path.join(ROOT, f"stretch_solver_{ids[0]}.txt"), "a", encoding="utf-8")

    def P(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); out.write(s + "\n"); out.flush()

    P("\nwords " + ", ".join(f"{t} " + "-".join(lp.LAT[x] for x in cw) for t, cw in zip(ids, ciph)))
    res = solve(ciph, bylen, beam=beam)
    P(f"{len(res)} readings kept (beam {beam}); best:")
    for sc, ws, maps in res[:25]:
        P(f"  {sc:7.1f}  " + " ".join(ws))
