import sys
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, lp, cumsum_key as CK
Ly = CK.layout(); c = Ly["c"].astype(int); n = len(c); w = Ly["w"]; sec = Ly["sec"]; cl = Ly["cl"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; ws = np.add.reduceat(c, first); beta = ws % 2; pos = np.arange(n) - first[wi]
NW = len(L)
print("words", NW, "even-sum", int((beta == 0).sum()), "share", round(float((beta == 0).mean()), 4), " z vs 0.5:", round(float(((beta == 0).sum() - NW / 2) / np.sqrt(NW / 4)), 2))
for l in range(1, 13):
    m = L == l
    exp = (1 + (1 / 29) ** l) / 2
    print(f"  L={l:2d}: {int((beta[m]==0).sum()):4d}/{int(m.sum()):4d} = {float((beta[m]==0).mean()):.3f} (random {exp:.3f})  z {float(((beta[m]==0).sum()-m.sum()*exp)/np.sqrt(m.sum()*exp*(1-exp))):+.2f}")
# order of the parity sequence
b = beta.astype(float) - beta.mean()
print("autocorrelation of the parity sequence, lags 1-20:", " ".join(f"{float((b[k:]*b[:-k]).mean()/b.var()):+.3f}" for k in range(1, 21)), " (sd", round(1/np.sqrt(NW), 3), ")")
runs = 1 + int((beta[1:] != beta[:-1]).sum()); print("runs", runs, "expected", NW / 2 + 0.5, "sd", round(np.sqrt(NW) / 2, 1))
# odd runes by place, even and odd words
b_r = c % 2
print("share of odd-index runes by place from the start (even-sum / odd-sum words, L>=4), expected about 14/29 = 0.483")
for j in range(0, 6):
    m = (pos == j) & (L[wi] >= max(4, j + 1))
    e = b_r[m & (beta[wi] == 0)]; o = b_r[m & (beta[wi] == 1)]
    print(f"  place {j}: even {e.mean():.3f} (n {len(e)})   odd {o.mean():.3f} (n {len(o)})")
print("from the end:")
for j in range(1, 5):
    m = (pos == L[wi] - j) & (L[wi] >= 4)
    e = b_r[m & (beta[wi] == 0)]; o = b_r[m & (beta[wi] == 1)]
    print(f"  place -{j}: even {e.mean():.3f} (n {len(e)})   odd {o.mean():.3f} (n {len(o)})")
# first / last rune distribution by parity class: chi-square
for nm, idx in (("first rune", first), ("last rune", first + L - 1)):
    m = L >= 3
    t = np.zeros((2, 29))
    for k in (0, 1):
        t[k] = np.bincount(c[idx[m & (beta == k)]], minlength=29)
    # compare within parity class of the rune (even runes among themselves, odd among themselves)
    for par in (0, 1):
        cols = np.arange(par, 29, 2); tt = t[:, cols]
        e = tt.sum(1, keepdims=True) * tt.sum(0, keepdims=True) / tt.sum()
        print(f"  {nm}, {'even' if par==0 else 'odd'}-index runes: chi-square even-sum vs odd-sum words {((tt-e)**2/e).sum():.1f} (df {len(cols)-1})")
# per section share
for s in np.unique(sec):
    m = sec[first] == s
    print(f"  section {s}: even-sum {int((beta[m]==0).sum())}/{int(m.sum())}")
