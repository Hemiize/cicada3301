"""Does a word take its key from a word of a given kind inside the five-word window?
The first-rune rule (odd-sum words of equal length within five words never begin alike) would make odd-sum
words addressable by (length, first rune).  Test every simple pairing: word E at t, partner O at t+d
(d = -5..5), kinds even/odd for both, partner of the same length or of any length, and the nearest
same-length partner before / after inside the window.  For every place pair (i in O, j in E):
if O[i] were the key rune of E[j] under any tableau, the table (O[i], E[j]) would not be flat.
Statistic: number of pairs of table entries falling in the same cell, against E[j] permuted.
Control: English under a random tableau, keyed by the nearest odd-sum word of the same length before.
Output: window_partner_key.txt"""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK, agx_lib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Ly = CK.layout(); c0 = Ly["c"].astype(int); n = len(c0); w = Ly["w"]; sec = Ly["sec"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L); wsec = sec[first]
N = 29; NP = 5


def relations(beta):
    """dict name -> (E indices, O indices)"""
    R = {}
    t = np.arange(nw)
    for d in list(range(-5, 0)) + list(range(1, 6)):
        o = t + d; ok = (o >= 0) & (o < nw)
        ok[ok] &= wsec[t[ok]] == wsec[o[ok]]
        for ke, kn in ((0, "even"), (1, "odd")):
            for ko, on in ((0, "even"), (1, "odd")):
                m = ok.copy(); m[ok] &= (beta[t[ok]] == ke) & (beta[o[ok]] == ko)
                R[f"{kn} word, {on} word at {d:+d}, any length"] = (t[m], o[m])
                m2 = m.copy(); m2[m] &= L[t[m]] == L[o[m]]
                R[f"{kn} word, {on} word at {d:+d}, same length"] = (t[m2], o[m2])
    for ke, kn in ((0, "even"), (1, "odd")):
        for ko, on in ((0, "even"), (1, "odd")):
            for direction, dn in ((-1, "before"), (1, "after")):
                for same, sn in ((True, "of the same length"), (False, "of any length")):
                    for win in (5, 12):
                        E = []; O = []
                        for a in np.where(beta == ke)[0]:
                            for k in range(1, win + 1):
                                b = a + direction * k
                                if b < 0 or b >= nw or wsec[b] != wsec[a]:
                                    break
                                if beta[b] == ko and (not same or L[b] == L[a]):
                                    E.append(a); O.append(b); break
                        R[f"{kn} word, nearest {on} word {sn} {dn} within {win}"] = (np.array(E, int), np.array(O, int))
    return R


def coll(k, x):
    m = np.bincount(k * N + x, minlength=N * N); return float((m * (m - 1) // 2).sum())


def sweep(c, P, tag, rng, nperm=60, show=8):
    beta = np.add.reduceat(c, first) % 2
    G = np.full((nw, 12), -1)
    for j in range(12):
        ok = L > j; G[ok, j] = c[first[ok] + j]
    rows = []
    for name, (E, O) in relations(beta).items():
        if len(E) < 150:
            continue
        for i in range(NP):
            for j in range(NP):
                # E place j and also j + 5 (same alphabet), O place i
                ks = []; xs = []
                for jj in (j, j + 5):
                    ok = (G[E, jj] >= 0) & (G[O, i] >= 0)
                    ks.append(G[O[ok], i]); xs.append(G[E[ok], jj])
                k = np.concatenate(ks); x = np.concatenate(xs)
                if len(k) < 150:
                    continue
                obs = coll(k, x); nul = np.array([coll(k, rng.permutation(x)) for _ in range(nperm)])
                rows.append(((obs - nul.mean()) / (nul.std() + 1e-9), name, i + 1, j + 1, len(k)))
    rows.sort(key=lambda r: -r[0]); z = np.array([r[0] for r in rows])
    P(f"\n== {tag}: {len(rows)} tests; z mean {z.mean():+.2f}, sd {z.std():.2f}, largest {z.max():+.1f}, smallest {z.min():+.1f}")
    for r in rows[:show]:
        P(f"   z {r[0]:+6.1f}  {r[1]}: partner rune {r[2]} against rune {r[3]} ({r[4]} pairs)")
    return rows


if __name__ == "__main__":
    out = open(os.path.join(ROOT, "window_partner_key.txt"), "w", encoding="utf-8")

    def P(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); out.write(s + "\n"); out.flush()

    rng = np.random.default_rng(12)
    sweep(c0, P, "the text", rng)
    # control
    tok = agx_lib.english_tokens(); by = {}
    for t in tok:
        by.setdefault(len(t), []).append(t)
    beta0 = np.add.reduceat(c0, first) % 2
    for cname, same in (("nearest odd-sum word of the same length before within 5 (else a random key)", True), ("the odd-sum word before, if the previous word is odd-sum (else a random key)", False)):
        x = rng.integers(0, N, n); T = np.array([rng.permutation(N) for _ in range(N)])
        for t in range(nw):
            a = first[t]; l = L[t]
            while x[a:a + l].sum() % 2 != beta0[t]:
                x[a:a + l] = rng.integers(0, N, l)
        keyed = 0
        for t in range(nw):
            if beta0[t]:
                continue
            a = first[t]; l = L[t]; partner = None
            if same:
                for k in range(1, 6):
                    b = t - k
                    if b < 0 or wsec[b] != wsec[t]:
                        break
                    if beta0[b] == 1 and L[b] == l:
                        partner = b; break
            else:
                if t and beta0[t - 1] == 1 and wsec[t - 1] == wsec[t]:
                    partner = t - 1
            if partner is None:
                key = rng.integers(0, N, 5)
            else:
                kw = x[first[partner]:first[partner] + L[partner]]; key = np.resize(kw, 5); keyed += 1
            cand = by.get(int(l)) or by[max(q for q in by if q <= l)]
            for _ in range(80):
                p = np.resize(cand[rng.integers(len(cand))], l); y = T[key[np.arange(l) % 5], p]
                if y.sum() % 2 == 0:
                    x[a:a + l] = y; break
        P(f"\ncontrol: even-sum words keyed by {cname}; {keyed} words keyed")
        sweep(x, P, "control", rng, nperm=40, show=4)
