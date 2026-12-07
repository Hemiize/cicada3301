"""agx: shared code for the mechanism track.  fp(words) computes the 'sharing' fingerprint
(facts 1-6 of the brief) of a list of cipher words (numpy int arrays, runes 0..28), with the
standard permutation null (words dealt out again among slots of the same parity and length).
Also: the real cipher words, an English token stream (letter spelling), and simulation helpers."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import lp, cumsum_key as CK
from words2 import text_words, plain_spell

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M = 5; PAD = -1; KMAX = 6; DK = 25


def real_words():
    Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
    wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]
    return [c[first[i]:first[i] + L[i]] for i in range(len(L))]


_TOK = None
def english_tokens():
    global _TOK
    if _TOK is None:
        toks = []
        for pth in ("data/texts/emerson_essays1.txt", "downloads/mabinogion/pg5160.txt"):
            toks += [np.array(plain_spell(x)) for x in text_words(os.path.join(ROOT, pth))]
        _TOK = [x for x in toks if 0 < len(x) <= 14]
    return _TOK


def _class_tables(X, Ls, pos, lastr):
    """X: n x M first runes (PAD beyond the word), Ls lengths, pos text word numbers.
    Returns a flat vector of counts."""
    n = len(Ls); out = []
    plc = np.zeros(M); exact = np.zeros(4); eq = df = d1 = 0.0; f9 = f9n = 0.0
    cond_num = cond_den = 0.0
    for k in range(1, KMAX + 1):
        a, b = X[:-k], X[k:]; e = (a == b) & (a != PAD); ne = e.sum(1)
        plc += e.sum(0)
        for m in (1, 2, 3):
            exact[m] += (ne == m).sum() if m < 3 else (ne >= 3).sum()
        la, lb = Ls[:-k], Ls[k:]; d = np.abs(la - lb)
        eq += ne[d == 0].sum(); df += ne[d > 0].sum(); d1 += ne[d == 1].sum()
        near = (pos[k:] - pos[:-k] <= 5) & (d == 0)
        f9 += e[near, 0].sum(); f9n += near.sum()
        f0 = e[:, 0]
        cond_num += e[f0][:, 1:].sum(); cond_den += ((a[f0][:, 1:] != PAD) & (b[f0][:, 1:] != PAD)).sum()
    # distance in text words, place 0
    dist = np.zeros(3)
    for k in range(1, DK + 1):
        a, b = X[:-k, 0], X[k:, 0]; dd = pos[k:] - pos[:-k]; e = (a == b)
        dist[0] += e[dd == 1].sum(); dist[1] += e[(dd >= 2) & (dd <= 5)].sum(); dist[2] += e[(dd >= 6) & (dd <= 20)].sum()
    return np.r_[plc, exact[1:], eq, df, d1, dist, cond_num, cond_den, f9, f9n]


NAMES_T = ["p0", "p1", "p2", "p3", "p4", "x1", "x2", "x3+", "eqlen", "difflen", "dlen1", "d1_p0", "d2-5_p0", "d6-20_p0", "cnum", "cden", "f9", "f9n"]


def fp(words, nperm=60, rng=None, detail=False):
    rng = rng or np.random.default_rng(0)
    Lw = np.array([len(x) for x in words]); S = np.array([int(x.sum()) for x in words]); beta = S % 2
    allr = np.concatenate(words); h = np.bincount(allr, minlength=29); ex = len(allr) / 29
    f = {"dbl": int((allr[1:] == allr[:-1]).sum()), "chi2": float(((h - ex) ** 2 / ex).sum()),
         "even%": 100 * float((beta == 0).mean())}
    def echo(sel):
        e = n = 0
        for x, s in zip(words, sel):
            if s and len(x) > 5: e += int((x[5:] == x[:-5]).sum()); n += len(x) - 5
        return 100 * e / max(n, 1)
    f["e5even"] = echo(beta == 0); f["e5odd"] = echo(beta == 1)
    for cls, tag in ((0, "E"), (1, "O")):
        ix = np.flatnonzero(beta == cls); Ls = Lw[ix]
        X = np.full((len(ix), M), PAD)
        for k, i in enumerate(ix): X[k, :min(Lw[i], M)] = words[i][:M]
        lastr = np.array([words[i][-1] for i in ix])
        real = _class_tables(X, Ls, ix, lastr)
        grp = [np.flatnonzero(Ls == l) for l in np.unique(Ls)]
        nul = []
        for _ in range(nperm):
            p = np.arange(len(ix))
            for g in grp: p[g] = g[rng.permutation(len(g))]
            nul.append(_class_tables(X[p], Ls, ix, lastr[p]))
        nul = np.array(nul); mu = nul.mean(0); sd = nul.std(0) + 1e-9
        R = dict(zip(NAMES_T, real)); MU = dict(zip(NAMES_T, mu)); SD = dict(zip(NAMES_T, sd))
        if tag == "E":
            allp = real[:5].sum(); allmu = nul[:, :5].sum(1)
            f["E_all_exc"] = allp - allmu.mean(); f["E_all_z"] = (allp - allmu.mean()) / allmu.std()
            for nm in ("p0", "p1", "p2"):
                f[f"E_{nm}_exc"] = R[nm] - MU[nm]
            p34 = R["p3"] + R["p4"]; n34 = nul[:, 3] + nul[:, 4]; f["E_p34_exc"] = p34 - n34.mean()
            for nm in ("x1", "x2", "x3+"):
                f[f"E_{nm}_exc"] = R[nm] - MU[nm]
            f["E_cond%"] = 100 * R["cnum"] / max(R["cden"], 1)
            for nm in ("d1_p0", "d2-5_p0", "d6-20_p0"):
                f[f"E_{nm}_z"] = (R[nm] - MU[nm]) / SD[nm]
            for nm in ("eqlen", "difflen", "dlen1"):
                f[f"E_{nm}_z"] = (R[nm] - MU[nm]) / SD[nm]
            f["E_f9_z"] = (R["f9"] - MU["f9"]) / SD["f9"]
            f["E_eqlen_exc"] = R["eqlen"] - MU["eqlen"]; f["E_difflen_exc"] = R["difflen"] - MU["difflen"]
        else:
            allp = real[:5].sum(); allmu = nul[:, :5].sum(1)
            f["O_all_z"] = (allp - allmu.mean()) / allmu.std()
            f["O_eqlen_z"] = (R["eqlen"] - MU["eqlen"]) / SD["eqlen"]
            f["O_f9"] = R["f9"]; f["O_f9_null"] = MU["f9"]; f["O_f9_z"] = (R["f9"] - MU["f9"]) / SD["f9"]; f["O_f9_pairs"] = R["f9n"]
    return f


# ---------------------------------------------------------------- simulation helpers
def dbl_rule(y, prev, rng, p=0.81):
    y = y.copy()
    for j in range(len(y)):
        q = prev if j == 0 else y[j - 1]
        if y[j] == q and rng.random() < p:
            y[j] = (y[j] + rng.integers(1, 29)) % 29
    return y


def table(models, real, keys, nsim, out, rng):
    """models: name -> function(rng) returning words.  Prints model mean +- sd per statistic and the
    joint distance sum(((real - mean) / sd)^2) over keys."""
    res = {}
    for nm, fn in models.items():
        fs = [fp(fn(rng), rng=rng) for _ in range(nsim)]
        res[nm] = {k: (np.mean([f[k] for f in fs]), np.std([f[k] for f in fs]) + 1e-9) for k in fs[0]}
        print(f"  done {nm}", flush=True, file=sys.stderr)
    return res
