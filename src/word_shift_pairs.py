"""Same alphabets everywhere, plus one shift per word?  Model: c = A_j(p) + s_w (A_j the alphabet
of place j, s_w a shift that changes from word to word).  Two nearby words then differ by the
same amount d = s_1 - s_2 at every place where their plaintext letters agree, so the differences
d_j = c_1[j] - c_2[j] of a word pair repeat between places more often than chance.  Counted:
pairs of places j < j' (both below 5... and all places with j' - j not a multiple of 5 folded
mod 5) with d_j = d_j', leaving out d = 0 pairs counted before; the same for ratios
c_1[j] / c_2[j] mod 29 (one multiplier per word, runes numbered 1..29 mod 29 with 0 left out)
and for sums c_1[j] + c_2[j] (reflection).  Word pairs: k = 1..6 words apart in the same
sentence, counted among words of the same kind; kinds even-even, odd-odd, and even-odd by text
distance.  Null: words permuted among slots of the same parity and length.
Control: Emerson under five scrambled alphabets by place, the same for all words, plus a random
shift per word."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
from words2 import text_words, plain_spell
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = 29; rng = np.random.default_rng(31); M = 5; PAD = -1; K = 6
Ly = CK.layout(); c0 = Ly["c"].astype(int); w = Ly["w"]; sec = Ly["sec"]; cl = Ly["cl"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L)
sid = sec[first] * 10000 + cl[first]
INV = np.array([0] + [pow(x, -1, N) for x in range(1, N)])
PP = [(a, b) for a in range(M) for b in range(a + 1, M)]


def mat(c):
    X = np.full((nw, M), PAD)
    for k in range(nw): X[k, :min(L[k], M)] = c[first[k]:first[k] + min(L[k], M)]
    return X


def count(A, B):
    """A, B: n x M matrices of paired words.  Returns counts for difference, ratio, sum."""
    ok = (A != PAD) & (B != PAD)
    d = (A - B) % N; s = (A + B) % N
    a1 = (A + 1) % N; b1 = (B + 1) % N; okr = ok & (a1 != 0) & (b1 != 0); r = (a1 * INV[b1 % N]) % N
    out = np.zeros(7)
    for a, b in PP:
        m = ok[:, a] & ok[:, b]
        out[0] += m.sum()
        out[1] += (m & (d[:, a] == d[:, b]) & (d[:, a] != 0)).sum()
        out[2] += (m & (s[:, a] == s[:, b])).sum()
        mr = okr[:, a] & okr[:, b]
        out[3] += (mr & (r[:, a] == r[:, b]) & (r[:, a] != 1)).sum()
        out[4] += (m & (d[:, a] == 0) & (d[:, b] == 0)).sum()
        if b == a + 1:
            out[5] += (m & (d[:, a] == d[:, b]) & (d[:, a] != 0)).sum()
        else:
            out[6] += (m & (d[:, a] == d[:, b]) & (d[:, a] != 0)).sum()
    return out


def stat(c, beta, sidv):
    X = mat(c); res = {}
    for nm, sel in (("even-even", beta == 0), ("odd-odd", beta == 1)):
        ix = np.flatnonzero(sel); Y = X[ix]; s = sidv[ix]; tot = np.zeros(7)
        for k in range(1, K + 1):
            m = s[:-k] == s[k:]; tot += count(Y[:-k][m], Y[k:][m])
        res[nm] = tot
    tot = np.zeros(7)
    for k in range(1, K + 1):
        m = (sidv[:-k] == sidv[k:]) & (beta[:-k] != beta[k:]); tot += count(X[:-k][m], X[k:][m])
    res["even-odd"] = tot
    return res


def perm_words(c, beta):
    out = c.copy(); key = beta * 100 + L
    for kk in np.unique(key):
        ix = np.flatnonzero(key == kk); p = rng.permutation(ix)
        for a, b in zip(ix, p): out[first[a]:first[a] + L[a]] = c[first[b]:first[b] + L[b]]
    return out


NAMES = ["pairs of places", "equal difference (not 0)", "equal sum", "equal ratio (not 1)", "both places equal", "equal difference, neighbouring places", "equal difference, places further apart"]


def run(c, beta, label, R=300):
    real = stat(c, beta, sid); nul = [stat(perm_words(c, beta), beta, sid) for _ in range(R)]
    print(label)
    for nm in real:
        nn = np.array([v[nm] for v in nul]); line = f"   {nm}: {int(real[nm][0])} pairs of places;"
        for i in range(1, 7):
            line += f"  {NAMES[i]} {int(real[nm][i])} (permuted {nn[:, i].mean():.1f} +- {nn[:, i].std():.1f}, z {(real[nm][i] - nn[:, i].mean()) / nn[:, i].std():+.2f});"
        print(line)


if __name__ == "__main__":
    ws = np.add.reduceat(c0, first); beta = ws % 2
    run(c0, beta, "unread text")
    pt = [np.array(plain_spell(wd)) for wd in text_words(os.path.join(ROOT, "data", "texts", "emerson_essays1.txt"))[5000:5000 + nw]]
    al = [rng.permutation(N) for _ in range(5)]
    c = c0.copy(); pos = 0; LL = []
    # control keeps Emerson's own word lengths: rebuild the layout arrays locally
    Lc = np.array([len(x) for x in pt]); fc = np.r_[0, np.cumsum(Lc)[:-1]]
    cc = np.concatenate([(np.array([al[j % 5][v] for j, v in enumerate(x)]) + rng.integers(N)) % N for x in pt])
    L_save, first_save = L, first
    L, first = Lc, fc
    bc = (np.arange(nw) % 2)
    run(cc, bc, "control (Emerson, five alphabets by place for all words, random shift per word; kinds = alternate words)", R=60)
