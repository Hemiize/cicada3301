"""Odd-sum words as key names.  Odd-sum words of equal length within five words never begin alike, so
(length, first rune) could identify an odd-sum word inside the window.  If an even-sum word took its key
from the odd-sum word named that way, two even-sum words whose partners carry the same name would share
their alphabets: equal runes at the same place about three times as often as chance.
Partners tried: the r-th odd-sum word before / after (r = 1..4), the word at offset d = -5..5 when it is
odd-sum, the nearest odd-sum word of the same length before / after within five words.
Names tried: (length, first rune), first rune, (length, last rune), (first rune, second rune),
(length, index sum mod 29), the whole word, each also combined with the even-sum word's own length.
Null: names permuted among the even-sum words of equal length.  Control: keys planted by name.
Output: odd_name_key.txt"""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK, agx_lib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Ly = CK.layout(); c0 = Ly["c"].astype(int); n = len(c0); w = Ly["w"]; sec = Ly["sec"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L); wsec = sec[first]
N = 29; NP = 8


def grid(c):
    G = np.full((nw, NP), -1)
    for j in range(NP):
        ok = L > j; G[ok, j] = c[first[ok] + j]
    return G


def eqpairs(G, lab):
    ok = lab >= 0
    if ok.sum() < 2:
        return 0.0, 0.0
    u, inv = np.unique(lab[ok], return_inverse=True); Gs = G[ok]
    eq = 0.0; tot = 0.0
    for j in range(NP):
        h = Gs[:, j] >= 0
        M = np.zeros((len(u), N)); np.add.at(M, (inv[h], Gs[h, j]), 1)
        eq += (M * (M - 1) / 2).sum(); r = M.sum(1); tot += (r * (r - 1) / 2).sum()
    return eq, tot


def names(c):
    ws = np.add.reduceat(c, first)
    f0 = c[first]; f1 = np.where(L > 1, c[np.minimum(first + 1, n - 1)], 29); fl = c[first + L - 1]
    whole = np.array([hash(tuple(c[first[t]:first[t] + L[t]].tolist())) % (2 ** 40) for t in range(nw)])
    return {"(length, first rune)": L * 30 + f0, "first rune": f0, "(length, last rune)": L * 30 + fl, "(first rune, second rune)": f0 * 30 + f1,
            "(length, index sum mod 29)": L * 30 + ws % 29, "whole word": whole, "length": L.copy()}


def partners(beta):
    """name -> array over words: index of the partner word or -1"""
    P = {}
    odd = np.where(beta == 1)[0]
    rank_before = np.searchsorted(odd, np.arange(nw), side="left")      # number of odd words before t
    for r in range(1, 5):
        a = np.full(nw, -1); ok = rank_before - r >= 0; a[ok] = odd[rank_before[ok] - r]
        a[(a >= 0) & (wsec[np.maximum(a, 0)] != wsec)] = -1; P[f"odd-sum word number {r} before"] = a
        nxt = np.searchsorted(odd, np.arange(nw), side="right")
        a = np.full(nw, -1); ok = nxt + r - 1 < len(odd); a[ok] = odd[nxt[ok] + r - 1]
        a[(a >= 0) & (wsec[np.maximum(a, 0)] != wsec)] = -1; P[f"odd-sum word number {r} after"] = a
    t = np.arange(nw)
    for d in list(range(-5, 0)) + list(range(1, 6)):
        o = t + d; a = np.full(nw, -1); ok = (o >= 0) & (o < nw)
        ok[ok] &= (wsec[o[ok]] == wsec[t[ok]]) & (beta[o[ok]] == 1); a[ok] = o[ok]; P[f"the word at {d:+d} if odd-sum"] = a
    for direction, dn in ((-1, "before"), (1, "after")):
        a = np.full(nw, -1)
        for x in range(nw):
            for k in range(1, 6):
                b = x + direction * k
                if b < 0 or b >= nw or wsec[b] != wsec[x]:
                    break
                if beta[b] == 1 and L[b] == L[x]:
                    a[x] = b; break
        P[f"nearest odd-sum word of the same length {dn} within five"] = a
    return P


def sweep(c, Pr, tag, rng, nperm=120, show=8, beta_force=None):
    beta = np.add.reduceat(c, first) % 2 if beta_force is None else beta_force
    G = grid(c); NM = names(c); PT = partners(beta); rows = []
    ev = beta == 0; Gk = G[ev]; Lk = L[ev]
    groups = [np.where(Lk == l)[0] for l in np.unique(Lk)]
    for pn, pa in PT.items():
        for nn, nv in NM.items():
            for own in (False, True):
                lab = np.where(pa >= 0, nv[np.maximum(pa, 0)], -1)
                if own:
                    lab = np.where(lab >= 0, lab * 20 + np.minimum(L, 19), -1)
                lk = lab[ev]
                e, t = eqpairs(Gk, lk)
                if t < 300:
                    continue
                ne = []
                for _ in range(nperm):
                    x = lk.copy()
                    for g in groups:
                        x[g] = lk[rng.permutation(g)]
                    ne.append(eqpairs(Gk, x)[0])
                ne = np.array(ne); rows.append(((e - ne.mean()) / (ne.std() + 1e-9), pn, nn + (" + own length" if own else ""), int(e), ne.mean(), int(t)))
    rows.sort(key=lambda r: -r[0]); z = np.array([r[0] for r in rows])
    Pr(f"\n== {tag}: {len(rows)} tests; z mean {z.mean():+.2f}, sd {z.std():.2f}, largest {z.max():+.1f}, smallest {z.min():+.1f}")
    for r in rows[:show]:
        Pr(f"   z {r[0]:+6.1f}  {r[1]}, name {r[2]}: {r[3]} equal (permuted {r[4]:.0f}) of {r[5]} rune pairs")
    return rows


if __name__ == "__main__":
    out = open(os.path.join(ROOT, "odd_name_key.txt"), "w", encoding="utf-8")

    def Pr(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); out.write(s + "\n"); out.flush()

    rng = np.random.default_rng(21)
    sweep(c0, Pr, "the text", rng)
    tok = agx_lib.english_tokens(); by = {}
    for t in tok:
        by.setdefault(len(t), []).append(t)
    beta0 = np.add.reduceat(c0, first) % 2
    for pname, nname in (("odd-sum word number 1 before", "(length, first rune)"), ("odd-sum word number 2 after", "first rune")):
        x = c0.copy()                                   # odd-sum words stay as printed
        pa = partners(beta0)[pname]; nv = names(c0)[nname]
        TAB = {}; S = [rng.permutation(N) for _ in range(5)]
        for t in range(nw):
            if beta0[t]:
                continue
            a = first[t]; l = L[t]
            key = TAB.setdefault(int(nv[pa[t]]) if pa[t] >= 0 else -t - 1, rng.integers(0, N, 5))
            cand = by.get(int(l)) or by[max(q for q in by if q <= l)]
            for _ in range(80):
                p = np.resize(cand[rng.integers(len(cand))], l); j = np.arange(l) % 5
                y = np.array([S[jj][(pp + key[jj]) % N] for jj, pp in zip(j, p)])
                if y.sum() % 2 == 0:
                    break
            x[a:a + l] = y
        Pr(f"\ncontrol: the key of an even-sum word is fixed by the {nname} of the {pname}")
        sweep(x, Pr, "control", rng, nperm=40, show=4, beta_force=beta0)
