import sys
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np, lp, cumsum_key as CK
Ly = CK.layout(); c = Ly["c"].astype(int); sec = Ly["sec"]; w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L); wsec = sec[first]
W = [tuple(c[first[k]:first[k] + L[k]]) for k in range(nw)]
rng = np.random.default_rng(9)
def stats(Wx, win=10):
    # prefix-2 code per word (or -1), prefix-3 code
    p2 = np.array([w_[0] * 29 + w_[1] if len(w_) >= 2 else -1 - i for i, w_ in enumerate(Wx)])
    p3 = np.array([(w_[0] * 29 + w_[1]) * 29 + w_[2] if len(w_) >= 3 else -1 - i for i, w_ in enumerate(Wx)])
    s2 = np.array([w_[-2] * 29 + w_[-1] if len(w_) >= 2 else -1 - i for i, w_ in enumerate(Wx)])
    full = np.array([hash(w_) if len(w_) >= 2 else -1 - i for i, w_ in enumerate(Wx)])
    n = len(Wx); loc = np.zeros(n); tot2 = tot3 = totf = tots = 0
    for d in range(1, win):
        e2 = p2[:-d] == p2[d:]; e3 = p3[:-d] == p3[d:]; tot2 += e2.sum(); tot3 += e3.sum(); totf += (full[:-d] == full[d:]).sum(); tots += (s2[:-d] == s2[d:]).sum()
        loc[:-d] += e2
    # max number of prefix-2 pairs inside any window of `win` words: pairs (a,b) with a in window start..start+win-1-d
    cs = np.r_[0, np.cumsum(loc)]
    mx = max(cs[i + win] - cs[i] for i in range(n - win))
    return tot2, tot3, totf, tots, mx
real = stats(W)
nul = []
for _ in range(2000):
    Wn = list(W)
    for s_ in np.unique(wsec):
        idx = np.where(wsec == s_)[0]; p = rng.permutation(idx)
        for a, b in zip(idx, p): Wn[a] = W[b]
    nul.append(stats(Wn))
nul = np.array(nul, float)
for i, nm in enumerate(("pairs of words less than 10 apart with the same first two runes", "... the same first three runes", "... identical words (2+ runes)", "... the same last two runes", "largest number of first-two pairs starting inside one window of 10 words")):
    print(f"{nm}: {real[i]:.0f}; words shuffled inside sections {nul[:, i].mean():.2f} ± {nul[:, i].std():.2f}; share of shuffles at least as large {np.mean(nul[:, i] >= real[i]):.4f}")
