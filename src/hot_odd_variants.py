"""Odd-sum words inside hot stretches: are they under the stretch key in a displaced form?
(1) place offset: place a of the odd word against place b of the even-sum words of the stretch,
    offsets b - a from -4 to +4, places counted from the start or the end.
(2) a constant added to the whole word: for every odd word the best delta (0..28) such that
    c - delta agrees with the even-sum words at the same place; also 28 - c + delta (reflection).
Statistic = sum over the odd words; null = odd-sum words permuted among odd slots of the same
length over the whole text (400 times).  The same for even-sum words as a check of power: an
even word against the other even words of its stretch (delta = 0 should win)."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L); ws = np.add.reduceat(c, first); beta = ws % 2
M = 8; PAD = -1; W = 8
Xs = np.full((nw, M), PAD); Xe = np.full((nw, M), PAD)
for k in range(nw):
    r = c[first[k]:first[k] + L[k]]; Xs[k, :min(L[k], M)] = r[:M]; Xe[k, :min(L[k], M)] = r[::-1][:M]
ev = np.flatnonzero(beta == 0); od = np.flatnonzero(beta == 1); Y = Xs[ev]; Ls = L[ev]; ne = len(ev)
rng = np.random.default_rng(91)
def perm_e(Z):
    Q = Z.copy()
    for l in np.unique(Ls):
        ix = np.flatnonzero(Ls == l); Q[ix] = Z[rng.permutation(ix)]
    return Q
def win(Z):
    tot = np.zeros(len(Z) - W + 1)
    for g in range(1, W):
        a, b = Z[:-g], Z[g:]; e = ((a == b) & (a != PAD) & (b != PAD)).sum(1).astype(float); cs = np.r_[0, np.cumsum(e)]
        tot += cs[np.arange(len(Z) - W + 1) + W - g] - cs[np.arange(len(Z) - W + 1)]
    return tot
T = win(Y); nulls = np.array([win(perm_e(Y)) for _ in range(300)]); z = (T - nulls.mean(0)) / np.maximum(nulls.std(0), 1e-9)
for cut in (3.0, 2.5):
    hot = np.zeros(nw, bool)
    for s in np.flatnonzero(z > cut): hot[ev[s]:ev[s + W - 1] + 1] = True
    edges = np.flatnonzero(np.diff(np.r_[0, hot.astype(int), 0])); st = list(zip(edges[::2], edges[1::2]))
    # for each stretch: histogram of the even-sum words by place (from the start and from the end)
    HS = []; HE = []
    for a, b in st:
        hs = np.zeros((M, 29)); he = np.zeros((M, 29))
        for k in range(a, b):
            if beta[k] == 0:
                for p in range(min(L[k], M)): hs[p, Xs[k, p]] += 1; he[p, Xe[k, p]] += 1
        HS.append(hs); HE.append(he)
    slots = [(k, i) for i, (a, b) in enumerate(st) for k in range(a, b) if beta[k] == 1]
    print(f"cut z = {cut}: {len(st)} stretches, {len(slots)} odd-sum words inside, {int(sum(h.sum() for h in HS))} runes of even-sum words")
    def stats(order):
        """order[k] = word whose runes stand in slot k"""
        off = {}; best_add = 0.0; best_ref = 0.0; zero = 0.0
        for k, i in slots:
            q = order[k]
            for nm, Xo, H in (("start", Xs, HS[i]), ("end", Xe, HE[i])):
                r = Xo[q]; r = r[r != PAD]
                for o in range(-4, 5):
                    s = 0.0
                    for a_, v in enumerate(r):
                        b_ = a_ + o
                        if 0 <= b_ < M: s += H[b_, v]
                    off[(nm, o)] = off.get((nm, o), 0.0) + s
            r = Xs[q]; r = r[r != PAD]; H = HS[i]; pl = np.arange(len(r))
            add = np.array([H[pl, (r - d) % 29].sum() for d in range(29)]); ref = np.array([H[pl, (28 - r + d) % 29].sum() for d in range(29)])
            zero += add[0]; best_add += add[1:].max(); best_ref += ref.max()
        return off, best_add, best_ref, zero
    ident = np.arange(nw); real = stats(ident); res = []
    for _ in range(400):
        order = np.arange(nw)
        for l in np.unique(L[od]):
            ix = od[L[od] == l]; order[ix] = rng.permutation(ix)
        res.append(stats(order))
    print("   place offset b - a (odd word against the even-sum words of its stretch), z:")
    for nm in ("start", "end"):
        row = []
        for o in range(-4, 5):
            v = real[0][(nm, o)]; nn = np.array([r[0][(nm, o)] for r in res]); row.append(f"{o:+d}: {(v - nn.mean()) / nn.std():+.1f}")
        print(f"      counted from the {nm}: " + "  ".join(row))
    for nm, ix in (("same place, no change (delta 0)", 3), ("best constant added per word (delta 1..28)", 1), ("best reflection 28 - c + delta per word", 2)):
        v = real[ix]; nn = np.array([r[ix] for r in res]); print(f"   {nm}: {v:.0f} against {nn.mean():.1f} ± {nn.std():.1f}; z {(v - nn.mean()) / nn.std():+.2f}")
    # power check with the even-sum words themselves: leave one out
    tot0 = 0.0; totbest = 0.0
    for i, (a, b) in enumerate(st):
        for k in range(a, b):
            if beta[k] == 0:
                r = Xs[k]; r = r[r != PAD]; pl = np.arange(len(r)); H = HS[i].copy(); H[pl, r] -= 1
                add = np.array([H[pl, (r - d) % 29].sum() for d in range(29)]); tot0 += add[0]; totbest += add[1:].max()
    print(f"   check with the even-sum words (each against the others of its stretch): delta 0 gives {tot0:.0f}, the best other delta {totbest:.0f}")
    sys.stdout.flush()
