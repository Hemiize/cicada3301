"""Which split of the 29 runes into two classes separates the five-apart echo best?
Statistic: chi-square of the equal pairs against the parity of the number of class-1 runes in the
word.  Greedy search (flip one rune at a time, from the index-parity split and from random
splits).  Control: the same search on equal flags dealt at random over the pairs."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
n = len(c); wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L)
d = 5; same = wi[:-d] == wi[d:]; ix = np.flatnonzero(same); eq = (c[ix] == c[ix + d]).astype(float); W = wi[ix]
# counts of each rune per word (nw x 29), mod 2
CNT = np.zeros((nw, 29), dtype=np.int64); np.add.at(CNT, (wi, c), 1); CP = (CNT % 2)[W]   # pairs x 29
def chi(col, flag):
    k = (CP @ col) % 2; p = flag.mean(); N1 = k.sum(); N0 = len(k) - N1; E1 = flag[k == 1].sum(); E0 = flag.sum() - E1
    return (E0 - N0 * p) ** 2 / (N0 * p * (1 - p)) + (E1 - N1 * p) ** 2 / (N1 * p * (1 - p)), E0, N0, E1, N1
def greedy(col, flag):
    col = col.copy(); best = chi(col, flag)[0]
    while True:
        gains = []
        for r in range(29):
            col[r] ^= 1; gains.append(chi(col, flag)[0]); col[r] ^= 1
        r = int(np.argmax(gains))
        if gains[r] <= best + 1e-9: return col, best
        col[r] ^= 1; best = gains[r]
def search(flag, rng, starts=12):
    out = []
    c0 = (np.arange(29) % 2).astype(np.int64); out.append(greedy(c0, flag))
    for _ in range(starts): out.append(greedy(rng.integers(0, 2, 29), flag))
    return max(out, key=lambda t: t[1])
rng = np.random.default_rng(5)
par = (np.arange(29) % 2).astype(np.int64)
print(f"index parity: chi-square {chi(par, eq)[0]:.1f}")
col, best = search(eq, rng)
x, E0, N0, E1, N1 = chi(col, eq)
print(f"best split found: chi-square {best:.1f}: even count {int(E0)}/{int(N0)}, odd count {int(E1)}/{int(N1)}")
print("   class 1:", " ".join(lp.LAT[r] for r in range(29) if col[r]), "| class 0:", " ".join(lp.LAT[r] for r in range(29) if not col[r]))
print(f"   runes on which it differs from index parity (or its complement): {min(int((col != par).sum()), int((col == par).sum()))}")
nul = []
for i in range(60):
    f = rng.permutation(eq); nul.append(search(f, rng, starts=6)[1])
nul = np.array(nul); print(f"control (flags dealt at random, same search): best chi-square {nul.mean():.1f} ± {nul.std():.1f}, largest {nul.max():.1f}; share at least as large as the real {np.mean(nul >= best):.3f}")
# single-rune statistics: echo against the parity of the count of ONE rune in the word
print("single runes (parity of that rune's count in the word): chi-square")
print("   " + " ".join(f"{lp.LAT[r]}:{chi(np.eye(29, dtype=np.int64)[r], eq)[0]:.1f}" for r in range(29)))
