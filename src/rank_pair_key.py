"""Message words and key words paired by RANK: is the i-th even-sum word enciphered with a key taken from the
i-th odd-sum word (counted in the whole text, in the section, in the clause or in the line; forwards or
backwards; with a shift of -3..3 ranks), or the other way round?  Feature of the partner: one rune (place 1-6
or one of the last three), its exact index sum, its prime sum, its length with first rune.  Statistic as in
context_rune_key.py: equal runes at one place among words whose partners agree in the feature (any alphabets).
Null: partners shuffled among words of the same length.  Control: planted.   Output: rank_pair_key.txt"""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_a = sys.argv; sys.argv = ["x"]
import context_rune_key as C
import agx_lib, lp
sys.argv = _a
N = 29; L = C.L; first = C.first; nw = C.nw; wsec = C.wsec; NJ = C.NJ; NF = C.NF
Ly = C.Ly; cl = Ly["cl"][first]; ln = Ly["ln"][first]; PR = np.array(lp.PRIME)
out = open(os.path.join(C.ROOT, "rank_pair_key.txt"), "w", encoding="utf-8")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); out.write(s + "\n"); out.flush()

def partners(beta):
    """for every word: the word of the other kind with the same rank inside a unit"""
    R = {}
    units = {"whole text": np.zeros(nw, int), "section": wsec, "clause": wsec * 100000 + cl, "line": wsec * 100000 + ln}
    for un, u in units.items():
        for back in (False, True):
            for sh in ((-3, -2, -1, 0, 1, 2, 3) if un in ("whole text", "section") else (0,)):
                r = np.full(nw, -1)
                for v in np.unique(u):
                    ids = np.where(u == v)[0]; ev = ids[beta[ids] == 0]; od = ids[beta[ids] == 1]
                    if back: od2, ev2 = od[::-1], ev[::-1]
                    else: od2, ev2 = od, ev
                    for a, b in ((ev, od2), (od, ev2)):
                        k = np.arange(len(a)) + sh; ok = (k >= 0) & (k < len(b)); r[a[ok]] = b[k[ok]]
                R[f"same rank in the {un}{', counted from the end' if back else ''}{f', shifted {sh:+d}' if sh else ''}"] = r
    return R

def sweep(c, tag, nperm=120, seed=1, show=8):
    G, Fg = C.grids(c); ws = np.add.reduceat(c, first); ps = np.add.reduceat(PR[c], first); beta = ws % 2
    R = partners(beta); rng = np.random.default_rng(seed); rows = []
    FN = [f"rune {j + 1}" for j in range(6)] + ["last rune", "second last rune", "third last rune", "index sum", "prime sum", "length and first rune", "length"]
    EXT = np.stack([ws, ps, L * 50 + c[first], L], 1)
    for kind, kn in ((0, "even-sum"), (1, "odd-sum")):
        sel = np.where(beta == kind)[0]; Lk = L[sel]; groups = [np.where(Lk == l)[0] for l in np.unique(Lk)]
        perms = []
        for _ in range(nperm):
            p = np.arange(len(sel))
            for g in groups: p[g] = g[rng.permutation(len(g))]
            perms.append(p)
        for rn, r in R.items():
            rr = r[sel]; FF = np.where(rr[:, None] >= 0, np.concatenate([Fg, EXT], 1)[np.maximum(rr, 0)], -1)
            for q in range(FF.shape[1]):
                f = FF[:, q]
                if q >= NF:                                  # word-level feature: all places together
                    u, f2 = np.unique(f, return_inverse=True); f2 = np.where(f >= 0, f2, -1)
                    def tot(ff):
                        s = 0
                        for j in range(NJ):
                            a = G[sel, j]; ok = (a >= 0) & (ff >= 0)
                            if ok.sum() < 50: continue
                            M = np.zeros((len(u), N)); np.add.at(M, (ff[ok], a[ok]), 1); s += (M * (M - 1) / 2).sum()
                        return s
                    e = tot(f2); ne = np.array([tot(f2[p]) for p in perms[:60]])
                    rows.append(((e - ne.mean()) / (ne.std() + 1e-9), kn, f"all places against the {FN[q]} of the word with the {rn}", int(e), ne.mean()))
                else:
                    for j in range(NJ):
                        a = G[sel, j]
                        if ((a >= 0) & (f >= 0)).sum() < 150: continue
                        e = C.eq(a, f); ne = np.array([C.eq(a, f[p]) for p in perms[:60]])
                        rows.append(((e - ne.mean()) / (ne.std() + 1e-9), kn, f"place {j + 1} against {FN[q]} of the word with the {rn}", int(e), ne.mean()))
    rows.sort(key=lambda x: -x[0]); z = np.array([x[0] for x in rows])
    P(f"\n== {tag}: {len(rows)} tests; z mean {z.mean():+.2f}, sd {z.std():.2f}, largest {z.max():+.1f}, smallest {z.min():+.1f}")
    for x in rows[:show]: P(f"   z {x[0]:+5.1f}  {x[1]:8s}  {x[2]}: {x[3]} equal (shuffled {x[4]:.0f})")

if __name__ == "__main__":
    sweep(C.c0, "the text")
    # control: odd-sum words random; the i-th even-sum word of a section keyed by runes 1-5 of the i-th odd-sum word
    rng = np.random.default_rng(8); tok = agx_lib.english_tokens(); by = {}
    for t in tok: by.setdefault(len(t), []).append(t)
    n = len(C.c0); beta0 = np.add.reduceat(C.c0, first) % 2; x = np.zeros(n, int); S = rng.permutation(N); TAB = rng.integers(0, N, (N, 5))
    for t in np.where(beta0 == 1)[0]:
        while True:
            r = rng.integers(0, N, L[t])
            if r.sum() % 2 == 1: break
        x[first[t]:first[t] + L[t]] = r
    for s in np.unique(wsec):
        ids = np.where(wsec == s)[0]; ev = ids[beta0[ids] == 0]; od = ids[beta0[ids] == 1]
        for i, t in enumerate(ev):
            l = L[t]; cand = by.get(int(l)) or by[max(k for k in by if k <= l)]; p = np.resize(cand[rng.integers(len(cand))], l)
            if i < len(od):
                o = od[i]; kw = x[first[o]:first[o] + L[o]]; key = np.array([TAB[kw[j % len(kw)], j] for j in range(5)])
            else: key = rng.integers(0, N, 5)
            y = S[(p + key[np.arange(l) % 5]) % N]
            if y.sum() % 2 == 1:
                y[-1] = (y[-1] + 1) % N
                if y.sum() % 2 == 1: y[-1] = (y[-1] + 1) % N
            x[first[t]:first[t] + l] = y
    sweep(x, "control: i-th even-sum word of a section keyed by the i-th odd-sum word", nperm=60, seed=3, show=5)
