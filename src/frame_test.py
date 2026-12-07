"""Outside record (susurr.app, D5-FRAME): in the whole rune stream the 'frame' C[i] = C[i+5] and
C[i+4] = C[i+9] occurs 28 times against 15.4, 27 of them across a word break.  Recount on our
index: frames C[i] = C[i+d] and C[i+s] = C[i+s+d] for d = 2..8 and s = 1..12; null: random runes
of the real counts without doubles at the real rate (Markov deal), 400 texts; then the frames of
(d = 5, s = 4) listed with word numbers and sum parities."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
N = 29
Ly = CK.layout(); c = Ly["c"].astype(int); n = len(c); w = Ly["w"]; sec = Ly["sec"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; ws = np.add.reduceat(c, first); beta = ws % 2; pos = np.arange(n) - first[wi]
rng = np.random.default_rng(12)
D = range(2, 9); SS = range(1, 13)


def frames(x):
    T = np.zeros((len(D), len(SS)), int)
    for a, d in enumerate(D):
        e = x[:-d] == x[d:]
        for b, s in enumerate(SS): T[a, b] = int((e[:-s] & e[s:]).sum())
    return T


real = frames(c); nul = []
for _ in range(400):
    x = rng.integers(0, N, n)
    for k in range(1, n):
        if x[k] == x[k - 1] and rng.random() < 0.81:
            while x[k] == x[k - 1]: x[k] = rng.integers(0, N)
    nul.append(frames(x))
nul = np.array(nul); z = (real - nul.mean(0)) / nul.std(0)
print("frames, real count (z); rows distance d, columns separation s = 1..12; chance about 15.4 each (s = d is a run of three, not a frame)")
for a, d in enumerate(D): print(f"   d={d}: " + " ".join(f"{real[a, b]:3d}({z[a, b]:+.1f})" for b in range(len(SS))))
zm = np.array([((t - nul.mean(0)) / nul.std(0)).max() for t in nul]); print(f"largest z of the table: real {z.max():+.2f}; null texts {zm.mean():.2f} +- {zm.std():.2f}, share >= real {np.mean(zm >= z.max()):.3f}")
e = c[:-5] == c[5:]; idx = np.flatnonzero(e[:-4] & e[4:])
print(f"frames d = 5, s = 4: {len(idx)}; inside one word {int((wi[idx] == wi[idx + 9]).sum())}; the pairs each inside one word but in different words {int(((wi[idx] == wi[idx + 5]) & (wi[idx + 4] == wi[idx + 9]) & (wi[idx] != wi[idx + 9])).sum())}")
for i in idx:
    ww = sorted(set(int(wi[i + k]) for k in (0, 4, 5, 9)))
    print(f"   rune {i:5d} sec {sec[i]:2d}: " + " ".join(lp.LAT[c[k]] + ("|" if k + 1 < n and wi[k + 1] != wi[k] else "") for k in range(i, i + 10)) + f"   words {ww} parities {[int(beta[q]) for q in ww]} places {[int(pos[i + k]) for k in (0, 4, 5, 9)]}")
