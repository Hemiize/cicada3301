"""Does the key of the even-sum words repeat with a period of its own in every section?
Every read section had its own key.  If the alphabets of an even-sum word are chosen by a counter that runs
through the section (word number, number among the even-sum words, rune position of the word start) modulo a
period P, two even-sum words whose counters differ by a multiple of P share their alphabets and their runes at
the same place are equal about twice as often as chance.  Pooled over sections with different P this looks
like diffuse sharing between nearby words, which is what the text shows.
Per section and counter: comb statistic for every P = sum over all pairs of even-sum words whose counter
difference is a multiple of P (up to 150 apart) of equal runes at the same place, as z against chance.
Null: the even-sum words of the section in random order.  Control: Emerson with a planted period.
Output: section_period_share.txt"""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK, agx_lib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Ly = CK.layout(); c0 = Ly["c"].astype(int); n = len(c0); w = Ly["w"]; sec = Ly["sec"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L)
wsec = sec[first]; NP = 6; N = 29; DMAX = 150


def grid(c):
    G = np.full((nw, NP), -1)
    for j in range(NP):
        ok = L > j; G[ok, j] = c[first[ok] + j]
    return G


def comb(G, ids, cnt, pmax):
    """ids: word indices (one kind, one section) in order; cnt: their counter values.  z per period 2..pmax"""
    m = len(ids); A = G[ids]
    d = cnt[None, :] - cnt[:, None]
    iu = np.triu_indices(m, 1); dd = d[iu]
    keep = (dd > 0) & (dd <= DMAX); ii = iu[0][keep]; jj = iu[1][keep]; dd = dd[keep]
    a = A[ii]; b = A[jj]; v = (a >= 0) & (b >= 0); e = ((a == b) & v).sum(1); t = v.sum(1)
    E = np.bincount(dd, weights=e, minlength=DMAX + 1); T = np.bincount(dd, weights=t, minlength=DMAX + 1)
    z = np.zeros(pmax + 1)
    for P in range(2, pmax + 1):
        k = np.arange(P, DMAX + 1, P); ee = E[k].sum(); tt = T[k].sum()
        z[P] = (ee - tt / N) / np.sqrt(max(tt, 1) / N * (1 - 1 / N))
    return z


def counters(beta, ids):
    """three counters for the words ids of one section"""
    s0 = ids[0]
    allw = np.where(wsec == wsec[s0])[0]; base = allw[0]
    return {"word number": ids - base, "number among the even-sum words": np.arange(len(ids)), "rune position of the word start": first[ids] - first[base]}


def analyse(P, c, tag, rng, nnull=60, show=True):
    G = grid(c); beta = (np.add.reduceat(c, first) % 2); best = []
    for s in np.unique(wsec):
        ids = np.where((wsec == s) & (beta == 0))[0]
        if len(ids) < 40: continue
        C = counters(beta, ids)
        for cn, cnt in C.items():
            pmax = 60 if cn != "rune position of the word start" else 120
            z = comb(G, ids, cnt, pmax); top = int(np.argmax(z))
            nz = []
            for _ in range(nnull):
                perm = rng.permutation(len(ids)); Gp = G.copy(); Gp[ids] = G[ids[perm]]
                nz.append(comb(Gp, ids, cnt, pmax).max())
            nz = np.array(nz); zz = (z[top] - nz.mean()) / nz.std()
            best.append((zz, s, cn, top, z[top], nz.mean(), nz.std()))
            if show:
                o = np.argsort(-z)[:4]
                P(f"  section {s:2d} ({len(ids)} even-sum words), {cn}: best period {top} with z {z[top]:+.1f}; shuffled best {nz.mean():.1f} ± {nz.std():.1f} -> {zz:+.1f}; next: " + ", ".join(f"{int(k)}: {z[k]:+.1f}" for k in o[1:]))
    zs = np.array([b[0] for b in best]); P(f"== {tag}: {len(best)} section x counter cells; z of the best period against shuffled: mean {zs.mean():+.2f}, largest {zs.max():+.1f}")
    return best


def plant(rng, tok, period, kind):
    """Emerson; even-sum words (as flagged in the real text) get alphabets chosen by counter mod period, per section"""
    beta = (np.add.reduceat(c0, first) % 2); c = rng.integers(0, N, n)
    bylen = {}
    for x in tok:
        bylen.setdefault(len(x), []).append(x)
    for s in np.unique(wsec):
        ids = np.where((wsec == s) & (beta == 0))[0]
        if len(ids) < 2: continue
        cnt = counters(beta, ids)[kind]; T = np.array([[rng.permutation(N) for _ in range(5)] for _ in range(period)])
        for t, k in zip(ids, cnt):
            l = int(L[t]); p = bylen[l][int(rng.integers(len(bylen[l])))] if l in bylen else rng.integers(0, N, l)
            c[first[t]:first[t] + l] = T[k % period][np.arange(l) % 5, p]
    return c


if __name__ == "__main__":
    out = open(os.path.join(ROOT, "section_period_share.txt"), "w", encoding="utf-8")

    def P(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); out.write(s + "\n"); out.flush()

    rng = np.random.default_rng(12)
    analyse(P, c0, "the text", rng)
    tok = agx_lib.english_tokens()
    for period, kind in ((23, "word number"), (37, "number among the even-sum words"), (97, "rune position of the word start")):
        cp = plant(rng, tok, period, kind)
        P(f"\ncontrol: planted period {period} on '{kind}'")
        b = analyse(P, cp, f"control period {period}", rng, nnull=20, show=False)
        for r in sorted(b, key=lambda r: -r[0])[:4]:
            P(f"   section {r[1]}, {r[2]}: best period {r[3]}, z {r[4]:+.1f} ({r[0]:+.1f} against shuffled)")
