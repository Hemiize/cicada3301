"""Local version of the feature sweeps.  Nearby even-sum words share alphabets at the same place for about one
pair in four.  If something visible decides WHICH nearby words share (a local rule: key = table of the
neighbourhood indexed by a feature of the word), then among nearby pairs those with the same feature value
share always and the others never.  The global sweeps (all pairs of the text) could not see such a rule,
because the table changes from neighbourhood to neighbourhood.
Statistic per feature: among pairs of even-sum words in one clause, 1-11 words apart, the number of equal
runes at the same place (places 1-6) in pairs with EQUAL feature value, against the number expected from the
overall rate of nearby pairs; z from shuffling the feature among the even-sum words of each clause.
Features: everything in feature_key_sweep.features, own_sum_key.feats, plus positions modulo small numbers.
Control: Emerson, alphabets drawn per clause and per value of one feature.
Output: local_feature_key.txt"""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.argv = [sys.argv[0]]
import lp, cumsum_key as CK, agx_lib
import feature_key_sweep as FK
import own_sum_key as OS

ROOT = FK.ROOT; L = FK.L; first = FK.first; nw = FK.nw; sec = FK.sec; cl = FK.cl; ln = FK.ln
wsec = sec[first]; wcl = wsec * 100000 + cl[first]; wln = wsec * 100000 + ln[first]
N = 29; NP = 6; GAP = 11


def all_features(c):
    F, beta = FK.features(c)
    F2, _ = OS.feats(c)
    for k, v in F2.items(): F["own word: " + k] = v
    ev = np.cumsum(beta == 0) - 1                      # number among the even-sum words
    def pos_in(unit):
        r = np.zeros(nw, int); cnt = 0
        for t in range(nw):
            if t and unit[t] != unit[t - 1]: cnt = 0
            r[t] = cnt; cnt += 1
        return r
    pc = pos_in(wcl); pl = pos_in(wln); ps = pos_in(wsec)
    evc = np.zeros(nw, int); cnt = 0
    for t in range(nw):
        if t and wcl[t] != wcl[t - 1]: cnt = 0
        evc[t] = cnt; cnt += int(beta[t] == 0)
    rs = first - np.array([first[np.where(wsec == wsec[t])[0][0]] for t in range(nw)])
    for m in range(2, 13):
        F[f"word number in the clause mod {m}"] = pc % m; F[f"word number in the line mod {m}"] = pl % m
        F[f"word number in the section mod {m}"] = ps % m; F[f"number among the even-sum words mod {m}"] = ev % m
        F[f"number among the even-sum words of the clause mod {m}"] = evc % m
        F[f"rune position of the word start mod {m}"] = rs % m; F[f"own length mod {m}"] = L % m
    for m in (13, 17, 19, 23, 29):
        F[f"rune position of the word start mod {m}"] = rs % m
    F["line number in the section mod 2"] = ln[first] % 2; F["line number in the section mod 3"] = ln[first] % 3
    prevf = np.r_[-1, beta[:-1]]; nextf = np.r_[beta[1:], -1]
    F["kind of the previous word"] = prevf; F["kind of the next word"] = nextf
    F["kinds of the previous and the next word"] = np.where((prevf >= 0) & (nextf >= 0), prevf * 2 + nextf, -1)
    p2 = np.r_[-1, -1, beta[:-2]]; F["kinds of the two words before"] = np.where(p2 >= 0, p2 * 2 + prevf, -1)
    lastr = c[first + L - 1]
    F["own last rune"] = np.where(L >= 2, lastr, -1); F["own last rune parity"] = np.where(L >= 2, lastr % 2, -1)
    F["own last rune, own length"] = np.where(L >= 2, lastr * 50 + L, -1)
    return F, beta


def grid(c):
    G = np.full((nw, NP), -1)
    for j in range(NP):
        ok = L > j; G[ok, j] = c[first[ok] + j]
    return G


def near_pairs(beta, kind):
    I = []; J = []
    for g in range(1, GAP + 1):
        i = np.arange(nw - g); j = i + g
        ok = (beta[i] == kind) & (beta[j] == kind) & (wcl[i] == wcl[j])
        I += list(i[ok]); J += list(j[ok])
    return np.array(I), np.array(J)


BIASED = ("smallest index", "largest index", "own last rune", "XOR of the indices", "odd-index runes in the word")


def sweep(P, c, tag, rng, nperm=150, show=10, kinds=((0, "even-sum"), (1, "odd-sum")), beta_force=None):
    F, beta = all_features(c); G = grid(c); rows = []
    if beta_force is not None: beta = beta_force
    F = {k: v for k, v in F.items() if not any(b in k for b in BIASED)}      # these fix a rune of the word and are equal by construction
    for kind, kn in kinds:
        I, J = near_pairs(beta, kind); a = G[I]; b = G[J]; v = (a >= 0) & (b >= 0); m = ((a == b) & v)
        mp = m.sum(1); vp = v.sum(1); rate = mp.sum() / vp.sum()
        ids = np.where(beta == kind)[0]; groups = [ids[wcl[ids] == u] for u in np.unique(wcl[ids])]
        for name, lab in F.items():
            x = lab.copy()
            okp = (x[I] >= 0) & (x[J] >= 0)
            if okp.sum() < 300: continue
            eqf = okp & (x[I] == x[J])
            if eqf.sum() < 60 or eqf.sum() > 0.9 * okp.sum(): continue
            e = mp[eqf].sum(); t = vp[eqf].sum()
            ne = []
            for _ in range(nperm):
                y = x.copy()
                for g in groups:
                    y[g] = x[g[rng.permutation(len(g))]]
                q = (y[I] >= 0) & (y[J] >= 0) & (y[I] == y[J]); ne.append(mp[q].sum() - rate * vp[q].sum())
            ne = np.array(ne); stat = e - rate * t
            rows.append(((stat - ne.mean()) / (ne.std() + 1e-9), kn, name, int(e), int(t), e / max(t, 1), (mp[okp & ~eqf].sum()) / max(vp[okp & ~eqf].sum(), 1)))
    z = np.array([r[0] for r in rows])
    P(f"\n== {tag}: {len(rows)} tests; z mean {z.mean():+.2f}, sd {z.std():.2f}, largest {z.max():+.1f}, smallest {z.min():+.1f}")
    for r in sorted(rows, key=lambda r: -r[0])[:show]:
        P(f"   z {r[0]:+5.1f}  {r[1]:9s} {r[2]}: equal value {r[3]}/{r[4]} ({r[5] * 100:.2f} %), other value {r[6] * 100:.2f} %")
    return rows


def plant(rng, tok, fname, noise=True):
    """alphabets per clause and per value of the feature (computed on the REAL text's layout and kinds)"""
    F0, beta = all_features(FK.c); lab = F0[fname]
    bylen = {}
    for x in tok:
        bylen.setdefault(len(x), []).append(x)
    c = rng.integers(0, N, len(FK.c)); T = {}
    for t in range(nw):
        l = int(L[t]); p = bylen[l][int(rng.integers(len(bylen[l])))] if l in bylen else rng.integers(0, N, l)
        if beta[t] == 0 and lab[t] >= 0:
            key = (int(wcl[t]), int(lab[t]))
            if key not in T: T[key] = [rng.permutation(N) for _ in range(5)]
            A = T[key]
        else:
            A = [rng.permutation(N) for _ in range(5)]
        c[first[t]:first[t] + l] = [int(A[j % 5][q]) for j, q in enumerate(p)]
    return c, beta


if __name__ == "__main__":
    out = open(os.path.join(ROOT, "local_feature_key.txt"), "w", encoding="utf-8")

    def P(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); out.write(s + "\n"); out.flush()

    rng = np.random.default_rng(31)
    sweep(P, FK.c, "the text", rng)
    tok = agx_lib.english_tokens()
    for fname in ("previous word: length", "word number in the clause mod 4"):
        cp, beta0 = plant(rng, tok, fname)
        # the planted text's own flags differ from the real ones; test with the real flags by forcing them
        P(f"\ncontrol: alphabets per clause and per value of '{fname}' (the words flagged even-sum in the real text carry the planted rule)")
        sweep(P, cp, "control " + fname, rng, nperm=60, show=5, kinds=((0, "even-sum"), (1, "odd-sum")), beta_force=beta0)
