"""Do odd-sum words select the key of even-sum words?  There are 1,450 odd-sum and 1,446 even-sum
words.  Each even-sum word is tied to one odd-sum word (the last one before, the second last
before, the next one after, or the odd-sum word with the same running number plus a shift
-6..+6), and a feature of that odd-sum word (index sum mod 2..12, 29, 58; prime sum mod 29;
first, last, second rune; length; first + last; sum of the first five runes mod 29; the whole
word as a class for short words) is taken as the class of the even-sum word.  If the feature
picked the key, even-sum words of one class would share alphabets: same-place coincidences
inside classes (places 0..4) against the same count with the feature values permuted among
even-sum words of the same length.  Control: Emerson enciphered into the even-sum slots with
five alphabets picked by (index sum of the last odd-sum word before) mod 29."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
from words2 import text_words, plain_spell
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = 29; rng = np.random.default_rng(51); M = 5; PAD = -1
Ly = CK.layout(); c0 = Ly["c"].astype(int); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; last = first + L - 1; nw = len(L)
PR = np.array(lp.PRIME)


def build(c, beta):
    X = np.full((nw, M), PAD)
    for k in range(nw): X[k, :min(L[k], M)] = c[first[k]:first[k] + min(L[k], M)]
    ws = np.add.reduceat(c, first); ps = np.add.reduceat(PR[c], first)
    f5 = np.array([c[first[k]:first[k] + min(L[k], 5)].sum() for k in range(nw)])
    sec = np.where(L > 1, c[np.minimum(first + 1, last)], -1)
    F = {}
    for m in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 29, 58): F[f"index sum mod {m}"] = ws % m
    F["prime sum mod 29"] = ps % 29; F["prime sum mod 5"] = ps % 5; F["first rune"] = c[first]; F["last rune"] = c[last]; F["second rune"] = sec
    F["length"] = L; F["first + last rune mod 29"] = (c[first] + c[last]) % 29; F["sum of the first five runes mod 29"] = f5 % 29
    F["length and first rune"] = L * 100 + c[first]; F["first two runes"] = c[first] * 30 + sec
    od = np.flatnonzero(beta == 1); ev = np.flatnonzero(beta == 0)
    nodd_before = np.cumsum(beta == 1) - (beta == 1)          # odd words before each word
    A = {}
    kb = nodd_before[ev] - 1; A["last odd-sum word before"] = np.where(kb >= 0, od[np.clip(kb, 0, len(od) - 1)], -1)
    kb2 = kb - 1; A["second last odd-sum word before"] = np.where(kb2 >= 0, od[np.clip(kb2, 0, len(od) - 1)], -1)
    ka = nodd_before[ev]; A["next odd-sum word after"] = np.where(ka < len(od), od[np.clip(ka, 0, len(od) - 1)], -1)
    for s in range(-6, 7):
        kk = np.arange(len(ev)) + s; A[f"odd-sum word number = even-sum word number {s:+d}"] = np.where((kk >= 0) & (kk < len(od)), od[np.clip(kk, 0, len(od) - 1)], -1)
    return X, F, A, ev


def T(Y, lab):
    ok = lab >= 0; _, li = np.unique(lab[ok], return_inverse=True); nc = li.max() + 1; tot = 0.0
    for p in range(M):
        m = Y[ok][:, p] != PAD
        t = np.bincount(li[m] * N + Y[ok][m, p], minlength=nc * N); tot += (t * (t - 1) / 2).sum()
    return tot


def scan(c, beta, R=200, show=8, label=""):
    X, F, A, ev = build(c, beta); Y = X[ev]; Le = L[ev]
    groups = [np.flatnonzero(Le == l) for l in np.unique(Le)]
    names = []; real = []; labs = []
    for an, part in A.items():
        for fn, f in F.items():
            lab = np.where(part >= 0, f[np.clip(part, 0, nw - 1)], -1); names.append((an, fn)); labs.append(lab); real.append(T(Y, lab))
    real = np.array(real); nul = np.zeros((R, len(labs)))
    for r in range(R):
        perm = np.arange(len(ev))
        for g in groups: perm[g] = g[rng.permutation(len(g))]
        for i, lab in enumerate(labs): nul[r, i] = T(Y, lab[perm])
    good = nul.std(0) > 0; real = real[good]; nul = nul[:, good]; names = [n for n, g in zip(names, good) if g]
    z = (real - nul.mean(0)) / nul.std(0); zn = (nul - nul.mean(0)) / nul.std(0)
    print(f"{label}: {len(names)} class systems; largest z {z.max():+.2f}; null largest {zn.max(1).mean():.2f} +- {zn.max(1).std():.2f} (largest {zn.max():.2f}); mean z {z.mean():+.2f}, sd {z.std():.2f}")
    for i in np.argsort(-z)[:show]: print(f"   z {z[i]:+.2f}  {names[i][1]} of the {names[i][0]}")
    return z, names


if __name__ == "__main__":
    ws = np.add.reduceat(c0, first); beta = ws % 2
    scan(c0, beta, label="unread text")
    # control
    pt = [np.array(plain_spell(wd)) for wd in text_words(os.path.join(ROOT, "data", "texts", "emerson_essays1.txt"))[5000:45000]]
    byL = {}
    for x in pt: byL.setdefault(len(x), []).append(x)
    used = {l: 0 for l in byL}; keys = [[rng.permutation(N) for _ in range(5)] for _ in range(N)]
    c = c0.copy(); lastodd = -1
    for k in range(nw):
        if beta[k] == 1: lastodd = k; continue
        if lastodd < 0 or L[k] not in byL: continue
        x = byL[L[k]][used[L[k]] % len(byL[L[k]])]; used[L[k]] += 1; al = keys[ws[lastodd] % N]
        c[first[k]:first[k] + L[k]] = [al[j % 5][v] for j, v in enumerate(x)]
    z, names = scan(c, beta, R=40, show=3, label="control (keys picked by index sum mod 29 of the last odd-sum word before; parity labels as in the real text)")
