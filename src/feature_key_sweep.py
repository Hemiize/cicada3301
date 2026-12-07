"""Is the key of a word a function of something the reader can see around it?
If key = F(feature) and the feature takes the same value for two words, they share the key, so their runes
at the same place are equal as often as plaintext letters are (about twice chance), however the alphabets
are built.  For every feature: equal runes at the same place among all pairs of words of one kind with the
same feature value.  Null: the feature values shuffled among the words of that kind and length.
Features use only the printed text: neighbours' lengths, first and last runes, index sums, prime sums,
positions in clause / line / section, running counts, and pairs of these.
Control: Emerson enciphered with a key per word taken from a table indexed by the feature.
Output: feature_key_sweep.txt"""
import sys, os, re, itertools
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK, agx_lib
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out = open(os.path.join(ROOT, "feature_key_sweep.txt"), "w", encoding="utf-8")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); out.write(s + "\n"); out.flush()

Ly = CK.layout(); c = Ly["c"].astype(int); n = len(c); w = Ly["w"]; sec = Ly["sec"]; cl = Ly["cl"]; ln = Ly["ln"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L)
PR = np.array(lp.PRIME)
N = 29; NP = 8

def features(c):
    ws = np.add.reduceat(c, first); ps = np.add.reduceat(PR[c], first); beta = ws % 2
    f0 = c[first]; fl = c[first + L - 1]
    wsec = sec[first]; wcl = cl[first]; wln = ln[first]
    F = {}
    def sh(a, k):                         # value of the word k places before (k>0) or after (k<0), inside the section
        r = np.full(nw, -1); 
        if k > 0: r[k:] = a[:-k]; ok = np.r_[np.zeros(k, bool), wsec[k:] == wsec[:-k]]
        else: r[:k] = a[-k:]; ok = np.r_[wsec[:k] == wsec[-k:], np.zeros(-k, bool)]
        r[~ok] = -1; return r
    base = {"length": L, "first rune": f0, "last rune": fl, "index sum mod 29": ws % N, "prime sum mod 29": ps % N,
            "index sum": ws, "parity": beta, "second rune": np.where(L > 1, c[np.minimum(first + 1, n - 1)], -1),
            "index sum mod 5": ws % 5, "prime sum mod 5": ps % 5, "length mod 5": L % 5}
    for k, kn in ((1, "previous word"), (2, "word two back"), (3, "word three back"), (-1, "next word"), (-2, "word two ahead")):
        for bn, a in base.items():
            F[f"{kn}: {bn}"] = sh(a, k)
    # positions
    def pos_in(unit):
        r = np.zeros(nw, int); cnt = 0
        for t in range(nw):
            if t and unit[t] != unit[t - 1]: cnt = 0
            r[t] = cnt; cnt += 1
        return r
    def back_in(unit):
        r = np.zeros(nw, int); cnt = 0
        for t in range(nw - 1, -1, -1):
            if t < nw - 1 and unit[t] != unit[t + 1]: cnt = 0
            r[t] = cnt; cnt += 1
        return r
    ucl = wsec * 100000 + wcl; uln = wsec * 100000 + wln
    F["place in clause"] = pos_in(ucl); F["place in clause from the end"] = back_in(ucl)
    F["place in line"] = pos_in(uln); F["place in line from the end"] = back_in(uln)
    psec = pos_in(wsec)
    for m in (5, 7, 11, 13, 17, 19, 23, 29, 31):
        F[f"word number in section mod {m}"] = psec % m
    # rune counts before the word
    rsec = np.zeros(nw, int); rcl = np.zeros(nw, int); rln = np.zeros(nw, int)
    for t in range(nw):
        rsec[t] = 0 if (t == 0 or wsec[t] != wsec[t - 1]) else rsec[t - 1] + L[t - 1]
        rcl[t] = 0 if (t == 0 or ucl[t] != ucl[t - 1]) else rcl[t - 1] + L[t - 1]
        rln[t] = 0 if (t == 0 or uln[t] != uln[t - 1]) else rln[t - 1] + L[t - 1]
    for m in (5, 29):
        F[f"runes before in section mod {m}"] = rsec % m; F[f"runes before in clause mod {m}"] = rcl % m; F[f"runes before in line mod {m}"] = rln % m
    F["runes before in clause"] = rcl; F["runes before in line"] = rln
    # running sums of the words before, inside the clause / line / section
    def run(a, unit, m):
        r = np.zeros(nw, int)
        for t in range(nw):
            r[t] = 0 if (t == 0 or unit[t] != unit[t - 1]) else (r[t - 1] + a[t - 1]) % m
        return r
    for m in (29,):
        F["sum of the clause so far mod 29"] = run(ws, ucl, m); F["sum of the line so far mod 29"] = run(ws, uln, m); F["sum of the section so far mod 29"] = run(ws, wsec, m)
        F["prime sum of the clause so far mod 29"] = run(ps, ucl, m); F["prime sum of the section so far mod 29"] = run(ps, wsec, m)
    # words of the other / same kind before
    def last_of(kind, a):
        r = np.full(nw, -1); cur = -1; cs = -1
        for t in range(nw):
            if t and wsec[t] != wsec[t - 1]: cur = -1
            r[t] = cur
            if beta[t] == kind: cur = a[t]
        return r
    for kind, kn in ((0, "last even-sum word before"), (1, "last odd-sum word before")):
        for bn in ("length", "first rune", "last rune", "index sum mod 29", "prime sum mod 29"):
            F[f"{kn}: {bn}"] = last_of(kind, base[bn])
    since = np.zeros(nw, int); cnt = 0
    for t in range(nw):
        since[t] = cnt; cnt = 0 if beta[t] == 0 else cnt + 1
    F["odd-sum words since the last even-sum word"] = since
    F["own length"] = L.copy()
    F["clause length in words"] = F["place in clause"] + F["place in clause from the end"]
    F["line length in words"] = F["place in line"] + F["place in line from the end"]
    F["last rune of the previous word + first rune of the next mod 29"] = np.where((F["previous word: last rune"] >= 0) & (F["next word: first rune"] >= 0), (F["previous word: last rune"] + F["next word: first rune"]) % N, -1)
    F["previous index sum + next index sum mod 29"] = np.where((F["previous word: index sum"] >= 0) & (F["next word: index sum"] >= 0), (F["previous word: index sum"] + F["next word: index sum"]) % N, -1)
    F["previous length, next length"] = np.where((F["previous word: length"] >= 0) & (F["next word: length"] >= 0), F["previous word: length"] * 50 + F["next word: length"], -1)
    F["previous length, own length"] = np.where(F["previous word: length"] >= 0, F["previous word: length"] * 50 + L, -1)
    F["next length, own length"] = np.where(F["next word: length"] >= 0, F["next word: length"] * 50 + L, -1)
    F["place in clause, own length"] = F["place in clause"] * 50 + L
    F["place in line, own length"] = F["place in line"] * 50 + L
    F["previous word: last rune, own length"] = np.where(F["previous word: last rune"] >= 0, F["previous word: last rune"] * 50 + L, -1)
    F["previous word: first rune, own length"] = np.where(F["previous word: first rune"] >= 0, F["previous word: first rune"] * 50 + L, -1)
    return F, beta

def grid(c):
    G = np.full((nw, NP), -1)
    for j in range(NP):
        ok = L > j; G[ok, j] = c[first[ok] + j]
    return G

def eqpairs(G, lab):
    """pairs of words with the same label: equal runes at the same place, and the number of rune pairs"""
    ok = lab >= 0; u, inv = np.unique(lab[ok], return_inverse=True); Gs = G[ok]
    eq = 0; tot = 0
    for j in range(NP):
        h = Gs[:, j] >= 0
        M = np.zeros((len(u), N)); np.add.at(M, (inv[h], Gs[h, j]), 1)
        eq += (M * (M - 1) / 2).sum(); r = M.sum(1); tot += (r * (r - 1) / 2).sum()
    return eq, tot

def sweep(c, tag, nperm=200, seed=1, show=12):
    F, beta = features(c); G = grid(c); rng = np.random.default_rng(seed); rows = []
    for kind, kn in ((0, "even-sum"), (1, "odd-sum"), (2, "all")):
        sel = np.ones(nw, bool) if kind == 2 else beta == kind
        Gk = G[sel]; Lk = L[sel]
        groups = [np.where(Lk == l)[0] for l in np.unique(Lk)]
        for name, lab in F.items():
            lk = lab[sel]
            if (lk >= 0).sum() < 200: continue
            e, t = eqpairs(Gk, lk)
            if t < 500: continue
            ne = []
            for _ in range(nperm):
                x = lk.copy()
                for g in groups:
                    x[g] = lk[rng.permutation(g)]
                ne.append(eqpairs(Gk, x)[0])
            ne = np.array(ne); rows.append(((e - ne.mean()) / (ne.std() + 1e-9), kn, name, int(e), ne.mean(), int(t)))
    rows.sort(key=lambda r: -r[0])
    z = np.array([r[0] for r in rows])
    P(f"\n== {tag}: {len(rows)} feature tests; z mean {z.mean():+.2f}, sd {z.std():.2f}, largest {z.max():+.1f}, smallest {z.min():+.1f}")
    for r in rows[:show]:
        P(f"   z {r[0]:+5.1f}  {r[1]:8s}  {r[2]}: {r[3]} equal (shuffled {r[4]:.0f}) of {r[5]} rune pairs")
    for r in rows[-4:]:
        P(f"   z {r[0]:+5.1f}  {r[1]:8s}  {r[2]}: {r[3]} equal (shuffled {r[4]:.0f}) of {r[5]} rune pairs")
    return rows

if __name__ == "__main__":
    rows = sweep(c, "the text")
    # controls: English in the same layout, key per word from a table indexed by a feature of the cipher text before it
    tok = agx_lib.english_tokens(); rng = np.random.default_rng(11)
    by = {}
    for t in tok:
        by.setdefault(len(t), []).append(t)
    def english():
        p = np.zeros(n, int)
        for t in range(nw):
            cand = by.get(int(L[t])) or by[max(k for k in by if k <= L[t])]
            x = cand[rng.integers(len(cand))]; p[first[t]:first[t] + L[t]] = np.resize(x, L[t])
        return p
    wsec = sec[first]
    for cn, share in (("key from (last rune of the previous word)", 1.0), ("key from (length of the previous word, own length)", 1.0), ("key from (last rune of the previous word), every second word; the others random", 0.5)):
        p = english(); x = np.zeros(n, int); TAB = rng.integers(0, N, (3000, 5)); S = rng.permutation(N)
        for t in range(nw):
            a = first[t]; l = L[t]
            if cn.startswith("key from (last rune") :
                f = x[a - 1] if t else 0
            else:
                f = (L[t - 1] if t else 0) * 50 + l
            k = TAB[f] if rng.random() < share else rng.integers(0, N, 5)
            x[a:a + l] = S[(p[a:a + l] + k[np.arange(l) % 5]) % N]
        sweep(x, "control, " + cn, nperm=60, seed=2, show=4)
