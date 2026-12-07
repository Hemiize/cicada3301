"""Are the even-sum 'words' real English words or arbitrary segments of a letter stream?
English function words make short words share letters far more than random letters do (IoC of the letters
of 2-letter tokens is large), and last letters of words are more concentrated than first letters.  If nearby
even-sum words share a key per place, the same-place coincidence excess should therefore sit in pairs of
short words and, for equal lengths, at the last place.  Segments of a letter stream would show the excess
spread evenly over lengths and places.
Statistic: excess of same-place equal runes (pairs of even-sum words k = 1..6 apart) over the permutation
null (even-sum words permuted among even-sum slots of the same length, 1,000x), split by the length class of
the pair, and for equal-length pairs by first vs last place.
Controls (same machinery): 1,446 English words (Emerson plain spelling) in order and 1,446 segments of the
same letter stream with the cipher's lengths, enciphered with a per-place key (period 5, restarting at each
word) that is shared within 30 % of the stretches of 10 words and fresh per word elsewhere."""
import sys, os; sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, lp, cumsum_key as CK
from words2 import text_words, plain_spell
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L)
ws = np.add.reduceat(c, first); beta = ws % 2
rng = np.random.default_rng(19)
M = 15; PAD = -1; K = 6
CLS = [("both <= 2", lambda a, b: (a <= 2) & (b <= 2)), ("one <= 2, other >= 3", lambda a, b: ((a <= 2) ^ (b <= 2))),
       ("both 3-4", lambda a, b: (a >= 3) & (a <= 4) & (b >= 3) & (b <= 4)), ("both >= 3, one >= 5", lambda a, b: (np.minimum(a, b) >= 3) & (np.maximum(a, b) >= 5))]
def build(ws_):
    X = np.full((len(ws_), M), PAD)
    for k, x in enumerate(ws_): X[k, :min(len(x), M)] = x[:M]
    return X
def stat(X, Ls):
    out = []
    for nm, f in CLS:
        e = 0
        for g in range(1, K + 1):
            a, b = X[:-g], X[g:]; ok = (a != PAD) & (b != PAD); s = f(Ls[:-g], Ls[g:])
            e += int(((a == b) & ok)[s].sum())
        out.append(e)
    # equal-length pairs (length >= 3): first place, last place
    ef = el = 0
    for g in range(1, K + 1):
        s = (Ls[:-g] == Ls[g:]) & (Ls[:-g] >= 3)
        ia = np.flatnonzero(s)
        ef += int((X[ia, 0] == X[ia + g, 0]).sum())
        el += int((X[ia, Ls[ia] - 1] == X[ia + g, Ls[ia] - 1]).sum())
    out += [ef, el]
    return np.array(out)
def counts(X, Ls):
    out = []
    for nm, f in CLS:
        n = 0
        for g in range(1, K + 1):
            a, b = X[:-g], X[g:]; ok = (a != PAD) & (b != PAD); n += int(ok[f(Ls[:-g], Ls[g:])].sum())
        out.append(n)
    n2 = sum(int(((Ls[:-g] == Ls[g:]) & (Ls[:-g] >= 3)).sum()) for g in range(1, K + 1))
    return out + [n2, n2]
def perm(X, Ls):
    Z = X.copy()
    for l in np.unique(Ls):
        ix = np.flatnonzero(Ls == l); Z[ix] = X[rng.permutation(ix)]
    return Z
NAMES = [n for n, _ in CLS] + ["equal length >= 3, first place", "equal length >= 3, last place"]
def report(label, wl, nperm=1000):
    X = build(wl); Ls = np.array([len(x) for x in wl]); r = stat(X, Ls); n = counts(X, Ls)
    nl = np.array([stat(perm(X, Ls), Ls) for _ in range(nperm)])
    print(f"== {label}")
    for k, nm in enumerate(NAMES):
        print(f"   {nm:32s} {r[k]:5d} of {n[k]:6d}  null {nl[:,k].mean():7.1f} ± {nl[:,k].std():5.1f}  excess {r[k]-nl[:,k].mean():+6.1f} ({100*(r[k]-nl[:,k].mean())/max(n[k],1):+.2f} % of pairs)  z {(r[k]-nl[:,k].mean())/nl[:,k].std():+.2f}")
    sys.stdout.flush()
ev = [c[first[i]:first[i] + L[i]] for i in np.flatnonzero(beta == 0)]
report("real even-sum words", ev)
od = [c[first[i]:first[i] + L[i]] for i in np.flatnonzero(beta == 1)]
report("real odd-sum words", od, 400)
tw = [np.array(plain_spell(x)) for x in text_words("data/texts/emerson_essays1.txt")]; tw = [x for x in tw if len(x)]
Lreal = L[beta == 0]
def encipher(wl, share=0.3):
    out = []; i = 0
    while i < len(wl):
        shared = rng.random() < share; key = rng.integers(0, 29, 5)
        for x in wl[i:i + 10]:
            k = key if shared else rng.integers(0, 29, 5)
            out.append((x + k[np.arange(len(x)) % 5]) % 29)
        i += 10
    return out
for rep in range(2):
    s0 = 3000 + rep * 20000
    words_ctrl = tw[s0:s0 + 1446]
    report(f"control {rep}: English words in order, 30 % of stretches share a key", encipher(words_ctrl), 300)
    stream = np.concatenate(tw[s0:s0 + 3000]); segs = []; p = 0
    for l in rng.permutation(Lreal): segs.append(stream[p:p + l]); p += l
    report(f"control {rep}: segments of the letter stream with the cipher's lengths, same keys", encipher(segs), 300)
