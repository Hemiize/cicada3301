"""Self-keyed test: if the per-place alphabet of an even-sum word depends on a quantity computed from the
word itself (its index sum S mod m, its first rune, its length...), the same-place sharing between nearby
even-sum words (k = 1..6 even words apart) must sit in pairs where that quantity agrees (or is related).
For each relation R(a, b): coincidences in pairs with R true vs. the permutation null (even-sum words
permuted among even-sum slots of the same length, 1,000 times).  The statistic per relation is the z of the
excess in the R-true pairs minus the z of the excess in R-false pairs ("concentration").  Best-of-scan
compared with the same scan on permuted data.
Planted control: English words (Emerson, plain spelling) enciphered per place with a key chosen by the
cipher's own S mod 4 (self-consistent: the encipherer tries both keys, keeps one whose result has the
right S mod 4) in stretches of 10 words with a shared pair of keys; keep only even-sum words."""
import sys, os; sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, lp, cumsum_key as CK
from words2 import text_words, plain_spell
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L)
ws = np.add.reduceat(c, first); beta = ws % 2
M = 14; PAD = -1; K = 6
rng = np.random.default_rng(11)

def build(words):
    X = np.full((len(words), M), PAD)
    for k, x in enumerate(words): X[k, :min(len(x), M)] = x[:M]
    return X

def feats(X, Ls):
    S = np.where(X == PAD, 0, X).sum(1)
    F = {}
    for m in (4, 6, 8, 10, 12, 14, 16, 18, 20, 24, 28, 30, 58):
        F[f"S mod {m}"] = S % m
    for m in (3, 5, 7, 9, 11, 13, 29):
        F[f"S mod {m} (odd m)"] = S % m
    F["length"] = Ls
    F["length mod 5"] = Ls % 5
    F["S//2 mod 2"] = (S // 2) % 2
    F["S//2 mod 5"] = (S // 2) % 5
    F["(S/2) mod 29"] = (S // 2) % 29
    F["S mod 29"] = S % 29
    F["number of odd runes"] = ((X % 2 == 1) & (X != PAD)).sum(1)
    F["number of odd runes mod 4"] = ((X % 2 == 1) & (X != PAD)).sum(1) % 4
    return F

def pairs_eq(X):
    out = []
    for g in range(1, K + 1):
        a, b = X[:-g], X[g:]; ok = (a != PAD) & (b != PAD)
        out.append((g, ((a == b) & ok).sum(1), ok.sum(1)))
    return out

def split_counts(X, Ls):
    F = feats(X, Ls); P = pairs_eq(X); res = {}
    for nm, f in F.items():
        et = nt = ef = nf = 0
        for g, e, n in P:
            same = f[:-g] == f[g:]
            et += e[same].sum(); nt += n[same].sum(); ef += e[~same].sum(); nf += n[~same].sum()
        res[nm] = (et, nt, ef, nf)
    return res

def perm_same_len(X, Ls):
    Z = X.copy()
    for l in np.unique(Ls):
        ix = np.flatnonzero(Ls == l); Z[ix] = X[rng.permutation(ix)]
    return Z

def analyse(X, Ls, nperm, label):
    real = split_counts(X, Ls)
    nulls = [split_counts(perm_same_len(X, Ls), Ls) for _ in range(nperm)]
    names = list(real)
    def zz(res, nl):
        out = {}
        for nm in names:
            et, nt, ef, nf = res[nm]
            Et = np.array([q[nm][0] for q in nl]); Ef = np.array([q[nm][2] for q in nl])
            zt = (et - Et.mean()) / max(Et.std(), 1e-9); zf = (ef - Ef.mean()) / max(Ef.std(), 1e-9)
            out[nm] = (zt, zf, et, Et.mean(), nt, ef, Ef.mean(), nf)
        return out
    R = zz(real, nulls)
    # null of the best concentration: use some permuted sets as "real" against the rest
    best_null = []
    for t in range(min(40, nperm // 5)):
        Rt = zz(nulls[t], nulls[:t] + nulls[t + 1:])
        best_null.append(max(v[0] - v[1] for v in Rt.values()))
    print(f"== {label}: pairs k=1..{K}; concentration = z(same) - z(different)")
    for nm in sorted(names, key=lambda q: -(R[q][0] - R[q][1])):
        zt, zf, et, Et, nt, ef, Ef, nf = R[nm]
        print(f"   {nm:26s} same: {et:4d}/{nt:5d} (null {Et:6.1f}) z {zt:+.2f} | different: {ef:4d}/{nf:5d} (null {Ef:6.1f}) z {zf:+.2f} | conc {zt - zf:+.2f}")
    bn = np.array(best_null)
    print(f"   best concentration {max(v[0]-v[1] for v in R.values()):+.2f}; on permuted data {bn.mean():+.2f} ± {bn.std():.2f} (max {bn.max():+.2f})")

# real data, even-sum words
sel = beta == 0
words = [c[first[i]:first[i] + L[i]] for i in np.flatnonzero(sel)]
if os.environ.get("AGM_SKIP_REAL") != "1": analyse(build(words), L[sel], 600, "real even-sum words")

# planted control
tw = [np.array(plain_spell(x)) for x in text_words("data/texts/emerson_essays1.txt")[5000:40000]]
tw = [x for x in tw if 0 < len(x) <= M]
out = []; pos = 0
while len(out) < 1446:
    keys = {r: rng.integers(0, 29, M) for r in (0, 2)}
    got = 0
    while got < 10:
        p = tw[pos % len(tw)]; pos += 1
        order = [0, 2] if rng.random() < .5 else [2, 0]
        done = False
        for r in order:
            cw = (p + keys[r][:len(p)]) % 29
            if cw.sum() % 4 == r: out.append(cw); done = True; break
        if done: got += 1
        else:
            # word that fits neither: a random odd-sum word would be written; here simply skipped
            pass
Lc = np.array([len(x) for x in out[:1446]])
analyse(build(out[:1446]), Lc, 300, "planted control (key chosen by S mod 4)")
