"""Is the sentence the unit inside which even-sum words share alphabets, or is it the distance?
1. same-place coincidences between even-sum words by k, split into same sentence / different sentence
2. per sentence: coincidences among all pairs of its even-sum words against the expectation; are
   some sentences far above (one key for the whole sentence) or is the excess spread evenly?
Null everywhere: even-sum words permuted among even-sum slots of the same length."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]; sec = Ly["sec"]; cl = Ly["cl"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L); ws = np.add.reduceat(c, first); beta = ws % 2
wsec = sec[first]; wcl = wsec * 10000 + cl[first]; _, clid = np.unique(wcl, return_inverse=True)
M = 14; PAD = -1
X = np.full((nw, M), PAD)
for k in range(nw): X[k, :min(L[k], M)] = c[first[k]:first[k] + min(L[k], M)]
rng = np.random.default_rng(12)
def perm(Y, Ls):
    Z = Y.copy()
    for l in np.unique(Ls):
        ix = np.flatnonzero(Ls == l); Z[ix] = Y[rng.permutation(ix)]
    return Z
for nm, sel in (("even-sum words", beta == 0), ("odd-sum words", beta == 1)):
    Y = X[sel]; Ls = L[sel]; S = clid[sel]; KM = 16
    def tab(Z):
        out = np.zeros((2, KM + 1)); cnt = np.zeros((2, KM + 1))
        for k in range(1, KM + 1):
            a, b = Z[:-k], Z[k:]; ok = (a != PAD) & (b != PAD); eq = (a == b) & ok; same = S[:-k] == S[k:]
            out[1, k] = eq[same].sum(); out[0, k] = eq[~same].sum(); cnt[1, k] = ok[same].sum(); cnt[0, k] = ok[~same].sum()
        return out, cnt
    T, N = tab(Y); nulls = np.array([tab(perm(Y, Ls))[0] for _ in range(400)]); mu = nulls.mean(0); sd = nulls.std(0)
    print(nm)
    for s, lab in ((1, "same sentence"), (0, "different sentence")):
        print(f"   {lab}: " + "  ".join(f"k={k}: {100 * T[s, k] / max(N[s, k], 1):.2f} ({(T[s, k] - mu[s, k]) / max(sd[s, k], 1e-9):+.1f})" for k in range(1, KM + 1)))
        for lo, hi in ((1, 3), (1, 6), (7, 16), (1, 16)):
            e = T[s, lo:hi + 1].sum(); nn = nulls[:, s, lo:hi + 1].sum(1); print(f"      k = {lo}..{hi}: {int(e)} of {int(N[s, lo:hi + 1].sum())}; permuted {nn.mean():.1f} ± {nn.std():.1f}; z {(e - nn.mean()) / nn.std():+.2f}")
    # all pairs inside a sentence, any distance
    def within(Z):
        e = np.zeros(S.max() + 1); n = np.zeros(S.max() + 1)
        for s in np.unique(S):
            ix = np.flatnonzero(S == s)
            if len(ix) < 2: continue
            B = Z[ix]
            for p in range(M):
                v = B[:, p]; v = v[v != PAD]
                if len(v) < 2: continue
                h = np.bincount(v, minlength=29); e[s] += (h * (h - 1) // 2).sum(); n[s] += len(v) * (len(v) - 1) // 2
        return e, n
    e, n = within(Y); ne = np.array([within(perm(Y, Ls))[0] for _ in range(400)])
    tot = ne.sum(1); print(f"   all pairs inside a sentence, any distance: {int(e.sum())} of {int(n.sum())} ({100 * e.sum() / n.sum():.2f} %); permuted {tot.mean():.1f} ± {tot.std():.1f}; z {(e.sum() - tot.mean()) / tot.std():+.2f}")
    ok = n >= 30; z = (e[ok] - ne[:, ok].mean(0)) / np.maximum(ne[:, ok].std(0), 1e-9)
    zn = (ne[:, ok] - ne[:, ok].mean(0)) / np.maximum(ne[:, ok].std(0), 1e-9)
    print(f"   per sentence ({ok.sum()} sentences with 30+ pairs): z mean {z.mean():+.2f}, sd {z.std():.2f} (permuted sd {zn.std(1).mean():.2f} ± {zn.std(1).std():.2f}); largest z {z.max():+.2f} (permuted largest {zn.max(1).mean():.2f} ± {zn.max(1).std():.2f}); sentences above z = 2: {(z > 2).sum()} (permuted {(zn > 2).sum(1).mean():.1f})")
    if nm.startswith("even"):
        idx = np.flatnonzero(ok); top = np.argsort(-z)[:8]
        for t in top:
            s = idx[t]; words = np.flatnonzero(sel)[S == s]
            print(f"      sentence {s} (section {wsec[words[0]]}, {int((clid == s).sum())} words, {len(words)} even): {int(e[s])} of {int(n[s])} = {100 * e[s] / n[s]:.1f} %, z {z[t]:+.1f}")
    sys.stdout.flush()
