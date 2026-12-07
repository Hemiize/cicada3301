"""First rune of odd-sum words = draw (no repeat within five words) + g(length)?
Then for nearby odd-sum words of lengths L1 != L2 the difference of first runes never equals g(L2)-g(L1):
one empty cell among 29 per length pair.  Tests: (1) per length pair, the emptiest difference cell;
(2) fit g by hill climbing to minimise repeats of f0 - g(L) among all nearby odd-sum pairs, against the
same fit on shuffled first runes (shuffled within words of equal length and kind, far apart);
(3) the same with f0 + ... (sum) and for even-sum words.  Control: planted draw + g(L)."""
import sys
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.argv = ["x"]
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
Ly = CK.layout(); c = Ly["c"].astype(int); n = len(c); w = Ly["w"]; sec = Ly["sec"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L)
ws = np.add.reduceat(c, first); beta = ws % 2; f0 = c[first]; wsec = sec[first]
rng = np.random.default_rng(5)
Lc = np.minimum(L, 10)

def pairs(kind, maxd=5):
    sel = np.where(beta == kind)[0]; A = []; B = []
    for d in range(1, maxd + 1):
        a = np.arange(nw - d); b = a + d
        ok = (beta[a] == kind) & (beta[b] == kind) & (wsec[a] == wsec[b])
        A.append(a[ok]); B.append(b[ok])
    return np.concatenate(A), np.concatenate(B)

def fit(f, A, B, restarts=6, sign=-1):
    """minimise number of pairs with f[a]-g(L[a]) == f[b]-g(L[b]) (sign -1) over g: 1..10 -> Z29"""
    best = 10 ** 9; bg = None
    la = Lc[A]; lb = Lc[B]; fa = f[A]; fb = f[B]
    for _ in range(restarts):
        g = rng.integers(0, 29, 11); g[1] = 0
        def cost(g): return int((((fa - g[la]) - (fb - g[lb])) % 29 == 0).sum())
        cur = cost(g); imp = True
        while imp:
            imp = False
            for l in rng.permutation(np.arange(2, 11)):
                old = g[l]; cs = []
                for v in range(29):
                    g[l] = v; cs.append(cost(g))
                v = int(np.argmin(cs))
                if cs[v] < cur: cur = cs[v]; g[l] = v; imp = True
                else: g[l] = old
        if cur < best: best = cur; bg = g.copy()
    return best, bg

def shuffled(f, kind):
    x = f.copy()
    for l in np.unique(L):
        idx = np.where((L == l) & (beta == kind))[0]
        x[idx] = f[rng.permutation(idx)]
    return x

def run(f, tag, kind=1, nsh=30, show=True):
    A, B = pairs(kind); raw = int((f[A] == f[B]).sum()); same = L[A] == L[B]
    best, g = fit(f, A, B)
    nb = [fit(shuffled(f, kind), A, B, restarts=3)[0] for _ in range(nsh)]
    nb = np.array(nb)
    print(f"{tag}: {len(A)} nearby pairs ({same.sum()} of equal length); repeats raw {raw} (chance {len(A) / 29:.0f}); after fitting g: {best}; shuffled first runes after fitting: {nb.mean():.1f} +- {nb.std():.1f} (min {nb.min()}) -> z {(best - nb.mean()) / nb.std():+.1f}")
    if show:
        print("    g by length 1..10:", g[1:].tolist())
        # per length pair, emptiest difference cell
        rows = []
        for l1 in range(1, 11):
            for l2 in range(1, 11):
                if l1 == l2: continue
                m = (Lc[A] == l1) & (Lc[B] == l2)
                if m.sum() < 60: continue
                h = np.bincount((f[B][m] - f[A][m]) % 29, minlength=29); e = m.sum() / 29
                rows.append((h.min(), e, l1, l2, int(h.argmin()), int(m.sum())))
        rows.sort(key=lambda r: r[0] - r[1])
        for r in rows[:6]:
            print(f"    lengths ({r[2]},{r[3]}): {r[5]} pairs, emptiest difference {r[4]}: {r[0]} (expected {r[1]:.1f})")
    return best

print("odd-sum words"); run(f0, "  the text", 1)
print("even-sum words"); run(f0, "  the text", 0, show=False)
# unordered version with both orders merged: g(L2)-g(L1) antisymmetric -> same as above (ordered by time), fine
# control: planted draw without repeat within the last 8 odd words + g(L)
x = f0.copy(); gt = rng.integers(0, 29, 30); recent = []
for t in range(nw):
    if beta[t] != 1: continue
    while True:
        d = int(rng.integers(29))
        if d not in recent[-8:]: break
    recent.append(d); x[t] = (d + gt[min(L[t], 10)]) % 29
print("control (draw that does not repeat within eight odd-sum words, plus g(length))"); run(x, "  control", 1, nsh=10)
# weaker control: no repeat within the last 3 odd words only
x = f0.copy(); recent = []
for t in range(nw):
    if beta[t] != 1: continue
    while True:
        d = int(rng.integers(29))
        if d not in recent[-3:]: break
    recent.append(d); x[t] = (d + gt[min(L[t], 10)]) % 29
print("control (no repeat within three odd-sum words)"); run(x, "  control", 1, nsh=10, show=False)
