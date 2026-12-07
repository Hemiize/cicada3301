"""Are the odd-sum words key carriers?  If the rune at place a of one word selected the alphabet
for place b of a neighbouring word, the table (rune at place a of word 1, rune at place b of
word 2) would not be flat, whatever the tableau.  All place pairs a, b = 0..4, for the word
directly before / after and for the nearest word of the other parity before / after, in the
four parity combinations.  Statistic: chi-square of the 29 x 29 table as z; null: words permuted
among slots of the same parity and length (keeps lengths and parities; breaks any link between
neighbours).  The pair (last rune of word 1, first rune of word 2) is left out when the words
touch (missing doubles).  Control: Emerson enciphered into the even-sum slots, the alphabet of
place j chosen by the rune at place j mod length of the last odd-sum word before."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
from words2 import text_words, plain_spell
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = 29; rng = np.random.default_rng(11)
Ly = CK.layout(); c0 = Ly["c"].astype(int); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L)
M = 5; PAD = -1


def mat(c):
    X = np.full((nw, M), PAD)
    for k in range(nw): X[k, :min(L[k], M)] = c[first[k]:first[k] + min(L[k], M)]
    return X


def chi(a, b):
    ok = (a != PAD) & (b != PAD)
    if ok.sum() < 200: return np.nan
    t = np.bincount(a[ok] * N + b[ok], minlength=N * N).reshape(N, N).astype(float)
    e = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / t.sum()
    with np.errstate(divide="ignore", invalid="ignore"): x = np.where(e > 0, (t - e) ** 2 / e, 0).sum()
    return x


def links(beta):
    """index of partner word for each relation; -1 if none."""
    ar = np.arange(nw); out = {}
    out["word before"] = ar - 1; nx = ar + 1; nx[-1] = -1; out["word after"] = nx
    for b in (0, 1):
        lastb = np.full(nw, -1); cur = -1
        for k in range(nw):
            lastb[k] = cur
            if beta[k] == b: cur = k
        nextb = np.full(nw, -1); cur = -1
        for k in range(nw - 1, -1, -1):
            nextb[k] = cur
            if beta[k] == b: cur = k
        nm = "even-sum" if b == 0 else "odd-sum"
        out[f"last {nm} word before"] = lastb; out[f"next {nm} word after"] = nextb
    return out


def allstats(X, beta):
    res = {}
    lk = links(beta)
    for rel, partner in lk.items():
        for tb in (0, 1):
            sel = np.flatnonzero((beta == tb) & (partner >= 0)); P = X[partner[sel]]; T = X[sel]
            for a in range(M):
                for b in range(M):
                    res[(rel, tb, a, b)] = chi(P[:, a], T[:, b])
            # same place counted from the end of the partner (last M runes)
    return res


def perm_words(c, beta):
    """permute words among slots of the same parity and length."""
    out = c.copy(); key = beta * 100 + L
    for kk in np.unique(key):
        ix = np.flatnonzero(key == kk); p = rng.permutation(ix)
        for a, b in zip(ix, p): out[first[a]:first[a] + L[a]] = c[first[b]:first[b] + L[b]]
    return out


def run(c, label, R=200):
    ws = np.add.reduceat(c, first); beta = ws % 2
    real = allstats(mat(c), beta); keys = [k for k in real if not np.isnan(real[k])]
    nul = np.array([[v[k] for k in keys] for v in (allstats(mat(perm_words(c, beta)), beta) for _ in range(R))])
    z = (np.array([real[k] for k in keys]) - nul.mean(0)) / nul.std(0)
    zn = (nul - nul.mean(0)) / nul.std(0)
    order = np.argsort(-z)
    print(f"{label}: {len(keys)} tables; largest z {z.max():+.2f}; null largest {zn.max(1).mean():.2f} +- {zn.max(1).std():.2f} (largest {zn.max():.2f}); mean z {z.mean():+.2f}, sd {z.std():.2f}")
    for i in order[:8]:
        rel, tb, a, b = keys[i]
        print(f"   z {z[i]:+.2f}  {rel}, place {a} -> place {b} of {'even' if tb == 0 else 'odd'}-sum words")
    # pooled same-place statistic per relation and target parity
    for rel in sorted({k[0] for k in keys}):
        for tb in (0, 1):
            ii = [i for i, k in enumerate(keys) if k[0] == rel and k[1] == tb and k[2] == k[3]]
            if ii:
                s = np.array([real[keys[i]] for i in ii]).sum(); ns = nul[:, ii].sum(1)
                print(f"   same place, {rel} -> {'even' if tb == 0 else 'odd'}-sum words: z {(s - ns.mean()) / ns.std():+.2f}")
    return z


if __name__ == "__main__":
    run(c0, "unread text")
    # control
    ws = np.add.reduceat(c0, first); beta = ws % 2
    pt = [x for wd in text_words(os.path.join(ROOT, "data", "texts", "emerson_essays1.txt"))[5000:40000] for x in [list(plain_spell(wd))]]
    tab = np.array([rng.permutation(N) for _ in range(N)])
    c = c0.copy(); lastodd = -1; byL = {}
    for x in pt: byL.setdefault(len(x), []).append(x)
    used = {l: 0 for l in byL}
    for k in range(nw):
        if beta[k] == 1: lastodd = k; continue
        if lastodd < 0 or L[k] not in byL: continue
        x = byL[L[k]][used[L[k]] % len(byL[L[k]])]; used[L[k]] += 1
        key = c0[first[lastodd]:first[lastodd] + L[lastodd]]
        c[first[k]:first[k] + L[k]] = [tab[key[j % len(key)], x[j]] for j in range(L[k])]
    # the planted words change parities; keep the original parity labels by fixing beta inside run via a wrapper
    X = mat(c); real = allstats(X, beta)
    keys = [k for k in real if not np.isnan(real[k])]
    def pw(cc):
        out = cc.copy(); key = beta * 100 + L
        for kk in np.unique(key):
            ix = np.flatnonzero(key == kk); p = rng.permutation(ix)
            for a, b in zip(ix, p): out[first[a]:first[a] + L[a]] = cc[first[b]:first[b] + L[b]]
        return out
    nul = np.array([[v[k] for k in keys] for v in (allstats(mat(pw(c)), beta) for _ in range(60))])
    z = (np.array([real[k] for k in keys]) - nul.mean(0)) / nul.std(0)
    i = int(np.argmax(z)); print(f"control (alphabet of place j of an even-sum word chosen by rune j of the last odd-sum word before): largest z {z.max():+.1f} at {keys[i]}")
    ii = [i for i, k in enumerate(keys) if k[0] == "last odd-sum word before" and k[1] == 0 and k[2] == k[3]]
    print("   same-place tables:", " ".join(f"{z[i]:+.1f}" for i in ii))
