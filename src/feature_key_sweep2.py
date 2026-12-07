"""Supplement to feature_key_sweep.py: the exact NUMBER of nearby words as key source (index sum and prime sum,
not reduced), for the nearest odd-sum and even-sum word before and after, the sums of the run of words of the
other kind in between, of the two neighbours together, of the clause / line so far (exact), and word counts.
Same statistic and null.  Output: feature_key_sweep2.txt"""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_a = sys.argv; sys.argv = ["x"]
import feature_key_sweep as F
import lp, agx_lib
sys.argv = _a
ROOT = F.ROOT; N = 29
out = open(os.path.join(ROOT, "feature_key_sweep2.txt"), "w", encoding="utf-8")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); out.write(s + "\n"); out.flush()
L = F.L; first = F.first; nw = F.nw; PR = F.PR; wsec = F.sec[first]; cl = F.cl[first]; ln = F.ln[first]

def feats(c):
    ws = np.add.reduceat(c, first); ps = np.add.reduceat(PR[c], first); beta = ws % 2; Ft = {}
    def nearest(kind, a, before=True, skip=0):
        r = np.full(nw, -1); hist = []
        rng_ = range(nw) if before else range(nw - 1, -1, -1)
        prev = None
        for t in rng_:
            if prev is not None and wsec[t] != wsec[prev]: hist = []
            r[t] = hist[-1 - skip] if len(hist) > skip else -1
            if beta[t] == kind: hist.append(a[t])
            prev = t
        return r
    for kind, kn in ((0, "even-sum"), (1, "odd-sum")):
        for before in (True, False):
            for skip in (0, 1):
                tag = f"{'second ' if skip else ''}nearest {kn} word {'before' if before else 'after'}"
                Ft[f"{tag}: index sum (exact)"] = nearest(kind, ws, before, skip); Ft[f"{tag}: prime sum (exact)"] = nearest(kind, ps, before, skip)
                Ft[f"{tag}: length and first rune"] = nearest(kind, L * 50 + c[first], before, skip)
                Ft[f"{tag}: length and last rune"] = nearest(kind, L * 50 + c[first + L - 1], before, skip)
                Ft[f"{tag}: first and last rune"] = nearest(kind, c[first] * 50 + c[first + L - 1], before, skip)
                Ft[f"{tag}: first two runes"] = nearest(kind, np.where(L > 1, c[first] * 50 + c[np.minimum(first + 1, len(c) - 1)], -1), before, skip)
    # run of words of the other kind since the last word of the same kind: sums and counts
    for kind, kn in ((0, "even-sum"), (1, "odd-sum")):
        rs = np.full(nw, -1); rp = np.full(nw, -1); rl = np.full(nw, -1); acc = [0, 0, 0]; seen = False
        for t in range(nw):
            if t and wsec[t] != wsec[t - 1]: acc = [0, 0, 0]; seen = False
            if beta[t] == kind:
                if seen: rs[t], rp[t], rl[t] = acc
                acc = [0, 0, 0]; seen = True
            else:
                acc[0] += ws[t]; acc[1] += ps[t]; acc[2] += L[t]
        Ft[f"{kn} words: index sum of the other-kind words since the last {kn} word"] = rs
        Ft[f"{kn} words: prime sum of the other-kind words since the last {kn} word"] = rp
        Ft[f"{kn} words: runes of the other-kind words since the last {kn} word"] = rl
    def sh(a, k):
        r = np.full(nw, -1)
        if k > 0: r[k:] = np.where(wsec[k:] == wsec[:-k], a[:-k], -1)
        else: r[:k] = np.where(wsec[:k] == wsec[-k:], a[-k:], -1)
        return r
    p1, n1 = sh(ws, 1), sh(ws, -1); q1, m1 = sh(ps, 1), sh(ps, -1)
    Ft["previous + next index sum (exact)"] = np.where((p1 >= 0) & (n1 >= 0), p1 + n1, -1)
    Ft["previous + next prime sum (exact)"] = np.where((q1 >= 0) & (m1 >= 0), q1 + m1, -1)
    Ft["previous prime sum (exact)"] = q1; Ft["next prime sum (exact)"] = m1; Ft["prime sum two back (exact)"] = sh(ps, 2)
    Ft["previous two index sums"] = np.where((p1 >= 0) & (sh(ws, 2) >= 0), p1 * 1000 + sh(ws, 2), -1)
    Ft["previous index sum, own length"] = np.where(p1 >= 0, p1 * 50 + L, -1); Ft["previous prime sum, own length"] = np.where(q1 >= 0, q1 * 50 + L, -1)
    def run(a, unit):
        r = np.zeros(nw, int)
        for t in range(nw): r[t] = 0 if (t == 0 or unit[t] != unit[t - 1]) else r[t - 1] + a[t - 1]
        return r
    ucl = wsec * 100000 + cl; uln = wsec * 100000 + ln
    Ft["index sum of the clause so far (exact)"] = run(ws, ucl); Ft["prime sum of the clause so far (exact)"] = run(ps, ucl)
    Ft["index sum of the line so far (exact)"] = run(ws, uln); Ft["prime sum of the line so far (exact)"] = run(ps, uln)
    for m in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 31, 37, 59, 109):
        Ft[f"index sum of the section so far mod {m}"] = run(ws, wsec) % m; Ft[f"prime sum of the section so far mod {m}"] = run(ps, wsec) % m
    return Ft, beta

def sweep(c, tag, nperm=150, seed=1, show=8):
    Ft, beta = feats(c); G = F.grid(c); rng = np.random.default_rng(seed); rows = []
    for kind, kn in ((0, "even-sum"), (1, "odd-sum"), (2, "all")):
        sel = np.ones(nw, bool) if kind == 2 else beta == kind
        Gk = G[sel]; Lk = L[sel]; groups = [np.where(Lk == l)[0] for l in np.unique(Lk)]
        for name, lab in Ft.items():
            lk = lab[sel]
            if (lk >= 0).sum() < 200: continue
            e, t = F.eqpairs(Gk, lk)
            if t < 300: continue
            ne = []
            for _ in range(nperm):
                x = lk.copy()
                for g in groups: x[g] = lk[rng.permutation(g)]
                ne.append(F.eqpairs(Gk, x)[0])
            ne = np.array(ne); rows.append(((e - ne.mean()) / (ne.std() + 1e-9), kn, name, int(e), ne.mean(), int(t)))
    rows.sort(key=lambda r: -r[0]); z = np.array([r[0] for r in rows])
    P(f"\n== {tag}: {len(rows)} feature tests; z mean {z.mean():+.2f}, sd {z.std():.2f}, largest {z.max():+.1f}, smallest {z.min():+.1f}")
    for r in rows[:show]: P(f"   z {r[0]:+5.1f}  {r[1]:8s}  {r[2]}: {r[3]} equal (shuffled {r[4]:.0f}) of {r[5]} rune pairs")

if __name__ == "__main__":
    sweep(F.c, "the text")
    tok = agx_lib.english_tokens(); rng = np.random.default_rng(12); by = {}
    for t in tok: by.setdefault(len(t), []).append(t)
    n = len(F.c); p = np.zeros(n, int)
    for t in range(nw):
        cand = by.get(int(L[t])) or by[max(k for k in by if k <= L[t])]
        p[first[t]:first[t] + L[t]] = np.resize(cand[rng.integers(len(cand))], L[t])
    # control: half of the words are random 'key words' (forced odd sum), the others are enciphered with a key taken from the number of the nearest key word before
    x = np.zeros(n, int); TAB = rng.integers(0, N, (400, 5)); S = rng.permutation(N); lastsum = 0
    for t in range(nw):
        a = first[t]; l = L[t]
        if rng.random() < 0.5:
            while True:
                r = rng.integers(0, N, l)
                if r.sum() % 2 == 1: break
            x[a:a + l] = r; lastsum = int(r.sum())
        else:
            k = TAB[lastsum % 400]; y = S[(p[a:a + l] + k[np.arange(l) % 5]) % N]
            if y.sum() % 2 == 1: y[-1] = (y[-1] + 1) % N if (y[-1] + 1) % N % 2 != y[-1] % 2 else y[-1]
            x[a:a + l] = y
    sweep(x, "control: message words keyed by the number of the nearest random odd-sum word before", nperm=50, seed=2, show=4)
