"""Does something next to a word pick its key?  For even-sum words: same-place coincidences
between pairs of words whose context feature agrees, against pairs where it differs.  Features
are taken from the slot (the words before and after in the text, the place in sentence and line,
counters), never from the word's own runes.  Null: even-sum words permuted among even-sum slots
of the same length (keeps every slot feature).  Two ranges: k = 1..6 and k = 1..60 (counted in
even-sum words).  Also English: how often do nearby words agree at the same place (to turn the
excess into a share of pairs with a common key)."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
from words2 import text_words, rune_spell
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]; sec = Ly["sec"]; cl = Ly["cl"]; ln = Ly["ln"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; last = first + L - 1; nw = len(L); ws = np.add.reduceat(c, first); beta = ws % 2
wsec = sec[first]; wcl = wsec * 10000 + cl[first]; wln = wsec * 10000 + ln[first]
_, clid = np.unique(wcl, return_inverse=True); firstw = np.r_[0, np.flatnonzero(np.diff(clid)) + 1]; pos_in_cl = np.arange(nw) - firstw[clid]
_, lnid = np.unique(wln, return_inverse=True); firstl = np.r_[0, np.flatnonzero(np.diff(lnid)) + 1]; pos_in_ln = np.arange(nw) - firstl[lnid]
clen = np.bincount(clid)[clid]
M = 14; PAD = -1
X = np.full((nw, M), PAD)
for k in range(nw): X[k, :min(L[k], M)] = c[first[k]:first[k] + min(L[k], M)]
ev = np.flatnonzero(beta == 0); Y = X[ev]; Ls = L[ev]; ne = len(ev)
def sh(a, d, fill=-9):
    out = np.full(nw, fill); 
    if d > 0: out[d:] = a[:-d]
    else: out[:d] = a[-d:]
    return out
F = {}
for d, nm in ((1, "word before"), (2, "second word before"), (-1, "word after"), (-2, "second word after")):
    F[f"length of the {nm}"] = sh(L, d); F[f"first rune of the {nm}"] = sh(c[first], d); F[f"last rune of the {nm}"] = sh(c[last], d)
    for m in (2, 3, 4, 5, 7, 29): F[f"index sum of the {nm} mod {m}"] = sh(ws % m, d)
    F[f"prime sum of the {nm} mod 29"] = sh(np.add.reduceat(np.array(lp.PRIME)[c], first) % 29, d)
F["lengths of the words before and after"] = sh(L, 1) * 100 + sh(L, -1)
F["parities of the words before and after"] = sh(beta, 1) * 2 + sh(beta, -1)
gap = np.zeros(nw, int); g = 0
for k in range(nw):
    gap[k] = g; g = 0 if beta[k] == 0 else g + 1
F["odd-sum words since the last even-sum word"] = np.minimum(gap, 5)
gapn = np.zeros(nw, int); g = 0
for k in range(nw - 1, -1, -1):
    gapn[k] = g; g = 0 if beta[k] == 0 else g + 1
F["odd-sum words until the next even-sum word"] = np.minimum(gapn, 5)
F["place in the sentence"] = pos_in_cl; F["place in the line"] = pos_in_ln; F["place from the end of the sentence"] = clen - 1 - pos_in_cl; F["length of the sentence"] = clen
F["own length"] = L
cs = np.cumsum(L) - L
for m in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 29):
    F[f"word number mod {m}"] = np.arange(nw) % m; F[f"rune number of the start mod {m}"] = cs % m; F[f"place in the sentence mod {m}"] = pos_in_cl % m
    en = np.cumsum(beta == 0) - 1; F[f"even-sum word number mod {m}"] = en % m
    rs = np.cumsum(np.where(beta == 0, L, 0)) - np.where(beta == 0, L, 0); F[f"rune number of the start, even-sum words only, mod {m}"] = rs % m
    F[f"running index sum before the word mod {m}"] = (np.cumsum(ws) - ws) % m
    F[f"index sum of the words before in the sentence mod {m}"] = (np.cumsum(ws) - ws - (np.cumsum(ws) - ws)[firstw[clid]]) % m
names = list(F); FE = np.array([F[n][ev] for n in names])
def pairs(K):
    I = []; J = []; P = []
    for k in range(1, K + 1):
        for p in range(M):
            ok = np.flatnonzero((Y[:-k, p] != PAD) & (Y[k:, p] != PAD)); I.append(ok); J.append(ok + k); P.append(np.full(len(ok), p))
    return np.concatenate(I), np.concatenate(J), np.concatenate(P)
rng = np.random.default_rng(9)
for K, NP in ((6, 300), (60, 100)):
    I, J, P = pairs(K); same = FE[:, I] == FE[:, J]; ns = same.sum(1)
    def zs(Z):
        eq = Z[I, P] == Z[J, P]; r = eq.mean(); e = (same & eq).sum(1)
        return (e - ns * r) / np.sqrt(np.maximum(ns * r * (1 - r), 1e-9)), e, r
    z, e, r = zs(Y); nm = []
    for _ in range(NP):
        Z = Y.copy()
        for l in np.unique(Ls):
            ix = np.flatnonzero(Ls == l); Z[ix] = Y[rng.permutation(ix)]
        nm.append(zs(Z)[0])
    nm = np.array(nm); mx = np.abs(nm).max(1)
    print(f"k = 1..{K}: {len(I)} same-place pairs, overall {100 * r:.2f} %; {len(names)} features; null largest |z| {mx.mean():.2f} ± {mx.std():.2f} (largest {mx.max():.2f})")
    zz = (z - nm.mean(0)) / nm.std(0)
    for t in np.argsort(-np.abs(zz))[:12]:
        print(f"   z {zz[t]:+.2f}  {names[t]}: pairs that agree {e[t]}/{ns[t]} = {100 * e[t] / max(ns[t], 1):.2f} %")
    sys.stdout.flush()
# English reference: same-place agreement between nearby words, rune spelling
for nm, rel in (("Emerson", "data/texts/emerson_essays1.txt"), ("Mabinogion", "downloads/mabinogion/pg5160.txt")):
    W = [list(rune_spell(x)) for x in text_words(os.path.join(ROOT, rel))[3000:23000]]; W = [x for x in W if x]
    E = np.full((len(W), M), PAD)
    for k, x in enumerate(W): E[k, :min(len(x), M)] = x[:M]
    EL = np.array([len(x) for x in W]); E2 = E[::2]; EL2 = EL[::2]           # every second word, like the even-sum words
    e = n = 0; h = np.zeros(6); es = ns_ = el = nl = 0
    for k in range(1, 7):
        a, b = E2[:-k], E2[k:]; ok = (a != PAD) & (b != PAD); m = ((a == b) & ok); e += m.sum(); n += ok.sum(); h += np.bincount(m.sum(1), minlength=6)[:6]
        short = np.minimum(EL2[:-k], EL2[k:]) <= 4; es += m[short].sum(); ns_ += ok[short].sum(); el += m[~short].sum(); nl += ok[~short].sum()
    print(f"{nm} (rune spelling, every second word, k = 1..6): same-place agreement {100 * e / n:.2f} %; shorter word up to 4 runes {100 * es / ns_:.2f} %, longer {100 * el / nl:.2f} %; pairs of words with 0/1/2/3/4 matching places: " + " / ".join(f"{100 * v / h.sum():.2f} %" for v in h[:5]))
