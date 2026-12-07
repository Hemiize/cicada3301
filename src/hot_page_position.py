"""Does the sharing between nearby even-sum words depend on where they stand on the page?
Same-place coincidences between even-sum words k = 1..6 apart, by the number of words from the
later word to the end of its page, from the earlier word to the start of its page, by line on
the page, and across a page break.  Null: even-sum words permuted among even-sum slots of the
same length (500 times).  Pages from the '%' marks of the transcription (57 pages)."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
from solved import S
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]; ln = Ly["ln"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L); ws = np.add.reduceat(c, first); beta = ws % 2
pg = []; p = 0
for k in range(7, 16):
    for ch in S[k]:
        if ch in lp.RUNE_IDX: pg.append(p)
        elif ch == "%": p += 1
    p += 1
pg = np.array(pg); wpg = pg[first]; wln = ln[first]
_, pid = np.unique(wpg, return_inverse=True); pf = np.r_[0, np.flatnonzero(np.diff(pid)) + 1]; plen = np.bincount(pid)
from_start = np.arange(nw) - pf[pid]; to_end = plen[pid] - 1 - from_start; line_on_page = wln - wln[pf[pid]]; lines_on_page = (wln[pf[pid] + plen[pid] - 1] - wln[pf[pid]] + 1)
M = 8; PAD = -1; K = 6
X = np.full((nw, M), PAD)
for k in range(nw): X[k, :min(L[k], M)] = c[first[k]:first[k] + min(L[k], M)]
ev = np.flatnonzero(beta == 0); Y = X[ev]; Ls = L[ev]; ne = len(ev)
I = []; J = []; P = []
for k in range(1, K + 1):
    for p in range(M):
        ok = np.flatnonzero((Y[:-k, p] != PAD) & (Y[k:, p] != PAD)); I.append(ok); J.append(ok + k); P.append(np.full(len(ok), p))
I = np.concatenate(I); J = np.concatenate(J); P = np.concatenate(P)
def binned(v, edges): return np.digitize(v, edges)
coords = {"words from the later word to the page end": (binned(to_end[ev[J]], [3, 6, 10, 15, 20, 30, 40]), ["0-2", "3-5", "6-9", "10-14", "15-19", "20-29", "30-39", "40+"]),
          "words from the earlier word to the page start": (binned(from_start[ev[I]], [3, 6, 10, 15, 20, 30, 40]), ["0-2", "3-5", "6-9", "10-14", "15-19", "20-29", "30-39", "40+"]),
          "same page": ((wpg[ev[I]] == wpg[ev[J]]).astype(int), ["across a page break", "same page"]),
          "line on the page of the later word, from the end": (np.minimum(lines_on_page[ev[J]] - 1 - line_on_page[ev[J]], 6), [str(v) for v in range(6)] + ["6+"]),
          "line on the page of the earlier word, from the start": (np.minimum(line_on_page[ev[I]], 6), [str(v) for v in range(6)] + ["6+"]),
          "last page of a section": (np.isin(wpg[ev[J]], [wpg[np.flatnonzero(Ly['sec'][first] == s)[-1]] for s in np.unique(Ly['sec'])]).astype(int), ["no", "yes"])}
rng = np.random.default_rng(101)
def counts(Z):
    eq = (Z[I, P] == Z[J, P]).astype(float); return {nm: np.bincount(C, weights=eq, minlength=len(lab)) for nm, (C, lab) in coords.items()}
real = counts(Y); nulls = []
for _ in range(500):
    Z = Y.copy()
    for l in np.unique(Ls):
        ix = np.flatnonzero(Ls == l); Z[ix] = Y[rng.permutation(ix)]
    nulls.append(counts(Z))
for nm, (C, lab) in coords.items():
    N = np.bincount(C, minlength=len(lab)); nn = np.array([x[nm] for x in nulls]); print(nm + ":")
    for v in range(len(lab)):
        if N[v]: print(f"   {lab[v]:>20}: {int(real[nm][v])} of {N[v]} ({100 * real[nm][v] / N[v]:.2f} %); permuted {nn[:, v].mean():.1f} ± {nn[:, v].std():.1f}; z {(real[nm][v] - nn[:, v].mean()) / nn[:, v].std():+.2f}")
# per page: excess on each page (pairs with both words on the page)
print("per page (pairs with both words on the page): z of the coincidence count")
same = wpg[ev[I]] == wpg[ev[J]]; pidx = pid[ev[I]]
def perpage(Z):
    eq = ((Z[I, P] == Z[J, P]) & same).astype(float); return np.bincount(pidx, weights=eq, minlength=len(plen))
rp = perpage(Y); npg = []
for _ in range(500):
    Z = Y.copy()
    for l in np.unique(Ls):
        ix = np.flatnonzero(Ls == l); Z[ix] = Y[rng.permutation(ix)]
    npg.append(perpage(Z))
npg = np.array(npg); zz = (rp - npg.mean(0)) / np.maximum(npg.std(0), 1e-9); zn = (npg - npg.mean(0)) / np.maximum(npg.std(0), 1e-9)
print("   " + " ".join(f"{v:+.1f}" for v in zz))
print(f"   sd of z over pages {zz.std():.2f} (permuted {zn.std(1).mean():.2f} ± {zn.std(1).std():.2f}); pages above z = 2: {(zz > 2).sum()} (permuted {(zn > 2).sum(1).mean():.1f}); largest {zz.max():.2f} (permuted {zn.max(1).mean():.2f} ± {zn.max(1).std():.2f})")
