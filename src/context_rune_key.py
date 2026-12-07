"""Key of one place of a word = a function of ONE RUNE of a neighbouring word (any alphabets)?
For word t, place j: feature = the rune at place j' (counted from the front, or from the end) of the word
k words away (k = -3..3, or the nearest even-sum / odd-sum word before or after).  If the key of place j is
a function of that rune, two words with the same feature rune have the same key at place j and their runes
there are equal about twice as often as chance.  Counted for words of each kind and for all words.
Null: the neighbour relation is broken by shuffling the feature runes among the words of the same kind and
length.  Second part: tables of rune pairs d apart in the running text, d = 1..60 (a key that is a function
of the rune d back).  Control: Emerson, key of place j = table[rune at place j of the previous word].
Output: context_rune_key.txt"""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cumsum_key as CK, agx_lib
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out = open(os.path.join(ROOT, "context_rune_key.txt"), "w", encoding="utf-8")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); out.write(s + "\n"); out.flush()
Ly = CK.layout(); c0 = Ly["c"].astype(int); n = len(c0); w = Ly["w"]; sec = Ly["sec"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L); wsec = sec[first]
N = 29; NJ = 6; NF = 9      # feature places: 0..5 from the front, 6..8 = last, second last, third last

def grids(c):
    G = np.full((nw, NJ), -1); Fg = np.full((nw, NF), -1)
    for j in range(NJ):
        ok = L > j; G[ok, j] = c[first[ok] + j]; Fg[ok, j] = c[first[ok] + j]
    for e in range(3):
        ok = L > e; Fg[ok, 6 + e] = c[first[ok] + L[ok] - 1 - e]
    return G, Fg

def neighbours(beta):
    R = {}
    for k in (1, 2, 3, -1, -2, -3):
        r = np.full(nw, -1); idx = np.arange(nw) - k; ok = (idx >= 0) & (idx < nw); ok[ok] &= wsec[idx[ok]] == wsec[ok]
        r[ok] = idx[ok]; R[f"{abs(k)} word{'s' if abs(k) > 1 else ''} {'before' if k > 0 else 'after'}"] = r
    for kind, kn in ((0, "even-sum"), (1, "odd-sum")):
        r = np.full(nw, -1); cur = -1
        for t in range(nw):
            if t and wsec[t] != wsec[t - 1]: cur = -1
            r[t] = cur
            if beta[t] == kind: cur = t
        R[f"nearest {kn} word before"] = r
        r = np.full(nw, -1); cur = -1
        for t in range(nw - 1, -1, -1):
            if t < nw - 1 and wsec[t] != wsec[t + 1]: cur = -1
            r[t] = cur
            if beta[t] == kind: cur = t
        R[f"nearest {kn} word after"] = r
    return R

def eq(a, f):
    ok = (a >= 0) & (f >= 0); M = np.zeros((N, N)); np.add.at(M, (f[ok], a[ok]), 1)
    return (M * (M - 1) / 2).sum()

def sweep(c, tag, nperm=200, seed=1, show=10):
    G, Fg = grids(c); beta = np.add.reduceat(c, first) % 2; R = neighbours(beta); rng = np.random.default_rng(seed); rows = []
    FN = [f"rune {j + 1}" for j in range(6)] + ["last rune", "second last rune", "third last rune"]
    for kind, kn in ((0, "even-sum"), (1, "odd-sum"), (2, "all")):
        sel = np.where(np.ones(nw, bool) if kind == 2 else beta == kind)[0]
        Lk = L[sel]; groups = [np.where(Lk == l)[0] for l in np.unique(Lk)]
        for rn, r in R.items():
            rr = r[sel]; FF = np.where(rr[:, None] >= 0, Fg[np.maximum(rr, 0)], -1)       # features of the neighbour
            perms = []
            for _ in range(nperm):
                p = np.arange(len(sel))
                for g in groups: p[g] = g[rng.permutation(len(g))]
                perms.append(p)
            for j in range(NJ):
                a = G[sel, j]
                if (a >= 0).sum() < 150: continue
                for q in range(NF):
                    f = FF[:, q]
                    if ((a >= 0) & (f >= 0)).sum() < 150: continue
                    e = eq(a, f); ne = np.array([eq(a, f[p]) for p in perms])
                    rows.append(((e - ne.mean()) / (ne.std() + 1e-9), kn, f"place {j + 1} against {FN[q]} of the word {rn}", int(e), ne.mean()))
    rows.sort(key=lambda x: -x[0]); z = np.array([x[0] for x in rows])
    P(f"\n== {tag}: {len(rows)} tests; z mean {z.mean():+.2f}, sd {z.std():.2f}, largest {z.max():+.1f}, smallest {z.min():+.1f}")
    for x in rows[:show]: P(f"   z {x[0]:+5.1f}  {x[1]:8s}  {x[2]}: {x[3]} equal (shuffled {x[4]:.0f})")
    for x in rows[-3:]: P(f"   z {x[0]:+5.1f}  {x[1]:8s}  {x[2]}: {x[3]} equal (shuffled {x[4]:.0f})")

def tables(c, tag, rng):
    beta = np.add.reduceat(c, first) % 2
    res = []
    for d in range(1, 61):
        a = c[:-d]; b = c[d:]; M = np.zeros((N, N)); np.add.at(M, (a, b), 1)
        if d == 1: np.fill_diagonal(M, 0)
        E = np.outer(M.sum(1), M.sum(0)) / M.sum()
        if d == 1: np.fill_diagonal(E, 0); E = E * M.sum() / E.sum()
        chi = ((M - E) ** 2 / np.where(E > 0, E, 1)).sum(); df = 28 * 28 - (29 if d == 1 else 0)
        res.append((chi - df) / np.sqrt(2 * df))
    res = np.array(res); o = np.argsort(-res)[:6]
    P(f"   pair tables in the running text, {tag}: z of chi-square for distances 1-60: mean {res.mean():+.2f}, sd {res.std():.2f}; largest " + ", ".join(f"d={int(k) + 1}: {res[k]:+.1f}" for k in o))

if __name__ == "__main__":
    rng = np.random.default_rng(4)
    sweep(c0, "the text"); tables(c0, "the text", rng)
    tok = agx_lib.english_tokens(); by = {}
    for t in tok: by.setdefault(len(t), []).append(t)
    for ci in range(2):
        p = np.zeros(n, int)
        for t in range(nw):
            cand = by.get(int(L[t])) or by[max(k for k in by if k <= L[t])]
            p[first[t]:first[t] + L[t]] = np.resize(cand[rng.integers(len(cand))], L[t])
        TAB = rng.integers(0, N, (N + 1, 6)); S = rng.permutation(N); x = np.zeros(n, int)
        for t in range(nw):
            a = first[t]; l = L[t]
            for j in range(l):
                if ci == 0:      # key of place j from rune j of the previous word (cyclic inside it)
                    f = x[first[t - 1] + j % L[t - 1]] if t else N
                else:            # key of every place from the last rune of the word two before
                    f = x[first[t - 1] - 1] if t > 1 else N
                x[a + j] = S[(p[a + j] + TAB[f, j % 6]) % N]
        sweep(x, "control: " + ("key of place j from rune j of the previous word" if ci == 0 else "key from the last rune of the word two before"), nperm=40, seed=3, show=4)
        tables(x, "control", rng)
    for t in range(3):
        y = rng.integers(0, N, n)
        for i in range(1, n):
            if y[i] == y[i - 1] and rng.random() < 0.81: y[i] = rng.integers(0, N)
        tables(y, f"random text {t + 1} with the doubles rule", rng)
