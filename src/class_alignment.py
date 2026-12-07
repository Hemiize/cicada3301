"""Do odd-sum words share alphabets with each other or with even-sum words under another alignment?
Pairs of words in the same sentence at most 12 words apart; classes even-even, odd-odd, even-odd,
odd-even; places counted from the start or from the end of each word; place a of the earlier word
against place b of the later one (0..5).  z against words permuted among slots of the same parity
and length (300 times)."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]; sec = Ly["sec"]; cl = Ly["cl"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L); ws = np.add.reduceat(c, first); beta = ws % 2
wsec = sec[first]; wcl = wsec * 10000 + cl[first]; _, clid = np.unique(wcl, return_inverse=True)
M = 6; PAD = -1; G = 12
Xs = np.full((nw, M), PAD); Xe = np.full((nw, M), PAD)
for k in range(nw):
    r = c[first[k]:first[k] + L[k]]; Xs[k, :min(L[k], M)] = r[:M]; Xe[k, :min(L[k], M)] = r[::-1][:M]
grp = beta * 100 + L
I = []; J = []
for g in range(1, G + 1):
    ok = np.flatnonzero(clid[:-g] == clid[g:]); I.append(ok); J.append(ok + g)
I = np.concatenate(I); J = np.concatenate(J)
rng = np.random.default_rng(21)
def mats(order):
    A = {"start": Xs[order], "end": Xe[order]}; out = {}
    for ca, cb in ((0, 0), (1, 1), (0, 1), (1, 0)):
        s = (beta[I] == ca) & (beta[J] == cb); i = I[s]; j = J[s]
        for al in ("start", "end"):
            for bl in ("start", "end"):
                a = A[al][i]; b = A[bl][j]
                eq = (a[:, :, None] == b[:, None, :]) & (a[:, :, None] != PAD) & (b[:, None, :] != PAD)
                out[(ca, cb, al, bl)] = eq.sum(0)
    return out
def counts():
    out = {}
    for ca, cb in ((0, 0), (1, 1), (0, 1), (1, 0)):
        s = (beta[I] == ca) & (beta[J] == cb); i = I[s]; j = J[s]
        for al, XA in (("start", Xs), ("end", Xe)):
            for bl, XB in (("start", Xs), ("end", Xe)):
                a = XA[i]; b = XB[j]; out[(ca, cb, al, bl)] = ((a[:, :, None] != PAD) & (b[:, None, :] != PAD)).sum(0)
    return out
real = mats(np.arange(nw)); N = counts(); nulls = []
for _ in range(300):
    order = np.arange(nw)
    for g in np.unique(grp):
        ix = np.flatnonzero(grp == g); order[ix] = rng.permutation(ix)
    nulls.append(mats(order))
names = {0: "even", 1: "odd"}
for key in real:
    R = real[key]; NN = np.array([n[key] for n in nulls]); Z = (R - NN.mean(0)) / np.maximum(NN.std(0), 1e-9)
    d = np.trace(R); dn = np.array([np.trace(x) for x in NN]); o = R.sum() - d; on = NN.sum((1, 2)) - dn
    # diagonals with a fixed offset b - a
    offs = []
    for off in range(-4, 5):
        v = np.trace(R, offset=off); vn = np.array([np.trace(x, offset=off) for x in NN]); offs.append(f"{off:+d}: {(v - vn.mean()) / vn.std():+.1f}")
    print(f"{names[key[0]]} then {names[key[1]]}, earlier word from the {key[2]}, later word from the {key[3]}: same place {int(d)} against {dn.mean():.0f} ± {dn.std():.0f} (z {(d - dn.mean()) / dn.std():+.2f}); other places {int(o)} against {on.mean():.0f} ± {on.std():.0f} (z {(o - on.mean()) / on.std():+.2f}); largest cell z {Z.max():+.1f} at a={np.unravel_index(Z.argmax(), Z.shape)[0]}, b={np.unravel_index(Z.argmax(), Z.shape)[1]}; by offset b-a: " + "  ".join(offs))
