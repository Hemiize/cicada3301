"""Is the rune distribution locally uneven?  (a) autocorrelation of the rune parity (index mod 2)
at lags 1..40; (b) number of even runes in windows of n runes against binomial; (c) chi-square of
the rune counts in windows of n runes against the flat expectation, compared with the text in
shuffled order; (d) the same for the runes at one place of the words (place 0, 1, 2) in windows of
n words; (e) the hottest windows."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]; sec = Ly["sec"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L); n = len(c)
rng = np.random.default_rng(2)
b = c % 2; bm = b - b.mean()
ac = [float((bm[:-g] * bm[g:]).mean() / bm.var()) for g in range(1, 41)]
print("(a) autocorrelation of the rune parity, lags 1..40 (sd of one value %.4f):" % (1 / np.sqrt(n)))
print("   " + " ".join(f"{v:+.3f}" for v in ac))
print(f"   sum over lags 1..10: {sum(ac[:10]):+.3f} (sd {np.sqrt(10 / n):.3f}); lags 1..40: {sum(ac):+.3f} (sd {np.sqrt(40 / n):.3f})")
def win_var(x, W):
    cs = np.r_[0, np.cumsum(x)]; s = cs[W::W] - cs[:-W:W][:len(cs[W::W])]; return s.var(), len(s)
print("(b) variance of the number of even runes in windows of n runes, real / shuffled (300 shuffles):")
for W in (6, 10, 16, 25, 40, 70, 120, 250):
    v, k = win_var(b, W); vn = np.array([win_var(rng.permutation(b), W)[0] for _ in range(300)])
    print(f"   n = {W}: {v:.2f} / {vn.mean():.2f} ± {vn.std():.2f}  (z {(v - vn.mean()) / vn.std():+.2f})")
def chi_win(x, W, K=29):
    m = len(x) // W; X = x[:m * W].reshape(m, W); H = np.zeros((m, K))
    for k in range(K): H[:, k] = (X == k).sum(1)
    return ((H - W / K) ** 2 / (W / K)).sum(1)
print("(c) mean chi-square of the rune counts per window of n runes, real / shuffled:")
for W in (15, 29, 58, 116, 232, 500):
    v = chi_win(c, W).mean(); vn = np.array([chi_win(rng.permutation(c), W).mean() for _ in range(300)])
    print(f"   n = {W}: {v:.2f} / {vn.mean():.2f} ± {vn.std():.2f}  (z {(v - vn.mean()) / vn.std():+.2f})")
print("(d) runes at one place of the words, windows of n words: mean chi-square real / words in shuffled order (among words that have the place):")
for p in (0, 1, 2, 3):
    x = c[first[L > p] + p]
    for W in (8, 15, 29, 58):
        v = chi_win(x, W).mean(); vn = np.array([chi_win(rng.permutation(x), W).mean() for _ in range(300)])
        print(f"   place {p}, n = {W}: {v:.2f} / {vn.mean():.2f} ± {vn.std():.2f}  (z {(v - vn.mean()) / vn.std():+.2f})")
# parity by place
print("(e) parity of the runes at one place, windows of n words: variance of the even count real / shuffled")
for p in (0, 1, 2):
    x = b[first[L > p] + p]
    for W in (6, 10, 16, 30):
        v, k = win_var(x, W); vn = np.array([win_var(rng.permutation(x), W)[0] for _ in range(300)])
        print(f"   place {p}, n = {W}: {v:.2f} / {vn.mean():.2f} ± {vn.std():.2f}  (z {(v - vn.mean()) / vn.std():+.2f})")
# same-place coincidence between nearby words, ALL words, as kappa by word distance for place 0..2 (reference to earlier result)
print("(f) all words: same-place coincidences between words g apart, g = 1..12 (%, chance 3.45):")
M = 6; PAD = -1; X = np.full((nw, M), PAD)
for k in range(nw): X[k, :min(L[k], M)] = c[first[k]:first[k] + min(L[k], M)]
for p in (0, 1, 2):
    row = []
    for g in range(1, 13):
        a, bb = X[:-g, p], X[g:, p]; ok = (a != PAD) & (bb != PAD); row.append(f"{100 * ((a == bb) & ok).sum() / ok.sum():.2f}")
    print(f"   place {p}: " + " ".join(row))
