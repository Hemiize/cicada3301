"""Where do even-sum words share their alphabets?  Diffuse everywhere, or concentrated in stretches where
one set of alphabets is held for many words (which would be solvable as a cryptogram)?
For every clause and every window of 12 consecutive even-sum words: equal runes at the same place among
all pairs of even-sum words in it, places 1-5, against chance; the same for the odd-sum words.
Null: the even-sum words of each section in random order (keeps every word, breaks neighbourhoods).
Output: hot_stretches.txt"""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Ly = CK.layout(); c = Ly["c"].astype(int); n = len(c); w = Ly["w"]; sec = Ly["sec"]; cl = Ly["cl"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L)
ws = np.add.reduceat(c, first); beta = ws % 2; wsec = sec[first]; wcl = wsec * 100000 + cl[first]
NP = 5; N = 29
G = np.full((nw, NP), -1)
for j in range(NP):
    ok = L > j; G[ok, j] = c[first[ok] + j]


def score(A):
    """A: rows = words, NP places (-1 = none).  equal pairs, pairs, per place"""
    e = t = 0
    for j in range(NP):
        x = A[:, j]; x = x[x >= 0]; m = len(x)
        if m < 2: continue
        h = np.bincount(x, minlength=N); e += int((h * (h - 1) // 2).sum()); t += m * (m - 1) // 2
    return e, t


def windows(order, kind, W=12):
    ids = np.array([t for t in order if beta[t] == kind]); out = []
    for s in range(0, len(ids) - W + 1):
        blk = ids[s:s + W]
        if wsec[blk[0]] != wsec[blk[-1]]: continue
        e, t = score(G[blk]); out.append((e, t, int(blk[0]), int(blk[-1])))
    return out


def zz(e, t):
    return (e - t / N) / np.sqrt(max(t, 1) / N * (1 - 1 / N))


if __name__ == "__main__":
    out = open(os.path.join(ROOT, "hot_stretches.txt"), "w", encoding="utf-8")

    def P(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); out.write(s + "\n"); out.flush()

    rng = np.random.default_rng(21)
    order = np.arange(nw)

    def shuffled(kind):
        o = order.copy()
        for s in np.unique(wsec):
            ids = np.where((wsec == s) & (beta == kind))[0]; o[ids] = ids[rng.permutation(len(ids))]
        return o

    for kind, kn in ((0, "even-sum"), (1, "odd-sum")):
        wn = windows(order, kind); z = np.array([zz(e, t) for e, t, _, _ in wn]); e_ = np.array([x[0] for x in wn])
        nmax = []; ntop = []; nvar = []
        for _ in range(200):
            o = shuffled(kind); ids = np.array([t for t in o if beta[t] == kind])
            # windows over the shuffled order (section membership is kept by construction)
            zs = []
            pos_sec = wsec[ids]
            for s in range(0, len(ids) - 12 + 1):
                blk = ids[s:s + 12]
                if pos_sec[s] != pos_sec[s + 11]: continue
                e, t = score(G[blk]); zs.append(zz(e, t))
            zs = np.array(zs); nmax.append(zs.max()); ntop.append((zs >= 3).sum()); nvar.append(zs.var())
        nmax = np.array(nmax); ntop = np.array(ntop); nvar = np.array(nvar)
        P(f"== {kn} words, windows of 12 words of this kind: {len(wn)} windows; z mean {z.mean():+.2f}, variance {z.var():.2f} (shuffled {nvar.mean():.2f} ± {nvar.std():.2f}); "
          f"largest {z.max():+.1f} (shuffled {nmax.mean():.1f} ± {nmax.std():.1f}, max {nmax.max():.1f}); windows with z >= 3: {(z >= 3).sum()} (shuffled {ntop.mean():.1f} ± {ntop.std():.1f})")
        seen = []
        for k in np.argsort(-z):
            a, b = wn[k][2], wn[k][3]
            if any(not (b < x or a > y) for x, y in seen): continue
            seen.append((a, b)); P(f"   words {a}-{b} (section {wsec[a]}): {wn[k][0]} equal of {wn[k][1]} pairs, z {z[k]:+.1f}")
            if len(seen) >= 12: break
    # per clause
    P("\nper clause (even-sum words, places 1-5):")
    rows = []
    for u in np.unique(wcl):
        ids = np.where((wcl == u) & (beta == 0))[0]
        if len(ids) < 5: continue
        e, t = score(G[ids]); ido = np.where((wcl == u) & (beta == 1))[0]; eo, to = score(G[ido]) if len(ido) >= 2 else (0, 0)
        rows.append((zz(e, t), u, len(ids), e, t, eo, to, int(ids[0]), int(ids[-1])))
    zc = np.array([r[0] for r in rows]); P(f"  {len(rows)} clauses with five or more even-sum words; z mean {zc.mean():+.2f}, sd {zc.std():.2f}; clauses with z >= 2.5: {(zc >= 2.5).sum()}")
    for r in sorted(rows, key=lambda r: -r[0])[:15]:
        P(f"   section {r[1] // 100000} clause {r[1] % 100000}: words {r[7]}-{r[8]}, {r[2]} even-sum words: {r[3]} equal of {r[4]} (z {r[0]:+.1f}); its odd-sum words: {r[5]} of {r[6]}")
    E = sum(r[3] for r in rows); T = sum(r[4] for r in rows); P(f"  all clauses together: {E} of {T} ({E / T * 100:.2f} %), z {zz(E, T):+.1f}")
