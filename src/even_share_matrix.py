"""Do nearby even-sum words share key material at SHIFTED places?
For two words of the same kind g words apart (g counted in all words, and separately in words of the same
kind), count equal runes between place j of the first and place j' of the second (j, j' = 0..5).
A key that is passed on rotated, or consumed continuously, would show off the diagonal.
Also the plain coincidence test at every lag in the runes of the even-sum words alone (and odd-sum alone).
Null: words permuted among slots of the same length and parity (keeps every word, destroys neighbourhood).
Output: even_share_matrix.txt"""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cumsum_key as CK
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out = open(os.path.join(ROOT, "even_share_matrix.txt"), "w", encoding="utf-8")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); out.write(s + "\n"); out.flush()

Ly = CK.layout(); c = Ly["c"].astype(int); n = len(c); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L)
ws = np.add.reduceat(c, first); beta = ws % 2
NP = 6

def grid(cc):
    G = np.full((nw, NP), -1)
    for j in range(NP):
        ok = L > j; G[ok, j] = cc[first[ok] + j]
    return G

def counts(G, ids, gaps, rank):
    """ids: word numbers of one kind in order. rank=True: gap counted among these words; else in all words."""
    res = np.zeros((len(gaps), NP, NP)); tot = np.zeros((len(gaps), NP, NP))
    pos = {int(x): i for i, x in enumerate(ids)}
    for gi, g in enumerate(gaps):
        if rank:
            a = ids[:-g]; b = ids[g:]
        else:
            a = np.array([x for x in ids if int(x) + g in pos], dtype=int); b = a + g
        A = G[a]; B = G[b]
        for j in range(NP):
            for k in range(NP):
                ok = (A[:, j] >= 0) & (B[:, k] >= 0)
                tot[gi, j, k] = ok.sum(); res[gi, j, k] = (ok & (A[:, j] == B[:, k])).sum()
    return res, tot

def permuted(rng):
    x = c.copy()
    for l in np.unique(L):
        for b in (0, 1):
            ids = np.where((L == l) & (beta == b))[0]; pm = rng.permutation(ids)
            for a, d in zip(ids, pm):
                x[first[a]:first[a] + l] = c[first[d]:first[d] + l]
    return x

rng = np.random.default_rng(5)
gaps = list(range(1, 13))
G = grid(c)
NUL = [grid(permuted(rng)) for _ in range(300)]
for b, nm in ((0, "even-sum"), (1, "odd-sum")):
    ids = np.where(beta == b)[0]
    for rank, rn in ((False, "gap in all words"), (True, "gap in words of this kind")):
        r, t = counts(G, ids, gaps, rank)
        nr = np.array([counts(g, ids, gaps, rank)[0] for g in NUL])
        mu = nr.mean(0); sd = nr.std(0) + 1e-9; z = (r - mu) / sd
        P(f"\n== {nm} words, {rn}")
        P("  same place, all places 0-5 together, per gap: " + "  ".join(f"g{g}: {int(r[i].trace())} ({mu[i].trace():.0f}, z {((r[i].trace() - mu[i].trace()) / (np.trace(nr[:, i], axis1=1, axis2=2).std() + 1e-9)):+.1f})" for i, g in enumerate(gaps)))
        off = ~np.eye(NP, dtype=bool)
        P("  different place, all together, per gap:        " + "  ".join(f"g{g}: {int(r[i][off].sum())} ({mu[i][off].sum():.0f}, z {((r[i][off].sum() - mu[i][off].sum()) / (nr[:, i][:, off].sum(1).std() + 1e-9)):+.1f})" for i, g in enumerate(gaps)))
        # shifts s = k - j, pooled over gaps 1-6 and 2-5
        for lo, hi in ((1, 6), (2, 5), (1, 1), (7, 12)):
            sl = slice(lo - 1, hi); line = []
            for s in range(-(NP - 1), NP):
                ob = sum(np.trace(r[i], offset=s) for i in range(lo - 1, hi))
                nn = np.array([sum(np.trace(q[i], offset=s) for i in range(lo - 1, hi)) for q in nr])
                line.append(f"{s:+d}: {int(ob)} ({nn.mean():.0f}, z {(ob - nn.mean()) / (nn.std() + 1e-9):+.1f})")
            P(f"  shift of place (second minus first), gaps {lo}-{hi}: " + "  ".join(line))
        # the full cell table for gaps 2-5
        ob = r[1:5].sum(0); nn = nr[:, 1:5].sum(1); zz = (ob - nn.mean(0)) / (nn.std(0) + 1e-9)
        P("  cells (place in first word = row, in second = column), gaps 2-5, z:")
        for j in range(NP):
            P("     " + "  ".join(f"{zz[j, k]:+5.1f}" for k in range(NP)) + "    counts " + " ".join(f"{int(ob[j, k]):3d}" for k in range(NP)))
        P(f"  largest |z| over all {len(gaps) * NP * NP} single cells: {np.abs(z).max():.1f}; in the permuted texts the largest is {np.mean([np.abs((q - mu) / sd).max() for q in nr[:100]]):.1f} on average")

# coincidences by lag in the runes of one kind of word alone
for b, nm in ((0, "even-sum"), (1, "odd-sum")):
    x = c[beta[wi] == b]; m = len(x); lags = np.arange(1, 401)
    k = np.array([(x[:-l] == x[l:]).sum() / (m - l) for l in lags])
    nk = []
    for t in range(100):
        y = permuted(rng)[beta[wi] == b]; nk.append([(y[:-l] == y[l:]).sum() / (m - l) for l in lags])
    nk = np.array(nk); z = (k - nk.mean(0)) / nk.std(0)
    o = np.argsort(-np.abs(z))[:8]
    P(f"\n== coincidences by lag in the runes of the {nm} words alone ({m} runes), lags 1-400: largest |z| " + ", ".join(f"lag {int(lags[i])}: {z[i]:+.1f}" for i in o) + f"; largest |z| in permuted texts {np.mean([np.abs((q - nk.mean(0)) / nk.std(0)).max() for q in nk]):.1f} on average")
