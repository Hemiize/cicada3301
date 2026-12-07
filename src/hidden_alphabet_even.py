"""Rerun of hidden_alphabet_climb.py on the words with an even index sum only (where the five-apart
echo sits at the full English rate).  Model: c = PI[sigma(p) + k], one fixed hidden alphabet PI,
a fresh added key for every word and place mod 5.  Then alpha(c_j) - alpha(c_(j+5)) with
alpha = PI^-1 is a plaintext difference, and its histogram over the unequal pairs is far from
flat.  The climb looks for the alpha with the largest chi-square.  Compared with the same pairs
after shuffling the second runes, with the odd-sum words, and with a planted text of the same
number of pairs."""
import sys, os, time
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
from words2 import text_words, plain_spell, rune_spell
N = 29
def chi(al, A, B):
    h = np.bincount((al[A] - al[B]) % N, minlength=N)[1:].astype(float); ex = h.sum() / 28
    return ((h - ex) ** 2 / ex).sum()
def climb(A, B, rng, restarts=8):
    best = 0.0
    for r in range(restarts):
        al = rng.permutation(N); cur = chi(al, A, B); improved = True
        while improved:
            improved = False
            for i in rng.permutation(N):
                for j in rng.permutation(N):
                    if i >= j: continue
                    al[i], al[j] = al[j], al[i]; v = chi(al, A, B)
                    if v > cur + 1e-9: cur = v; improved = True
                    else: al[i], al[j] = al[j], al[i]
        best = max(best, cur)
    return best
t0 = time.time(); rng = np.random.default_rng(21)
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; ws = np.add.reduceat(c, first)
d = 5; ix = np.flatnonzero(wi[:-d] == wi[d:]); A = c[ix]; B = c[ix + d]; par = ws[wi[ix]] % 2; ne = A != B
res = {}
for nm, m in (("even-sum words", ne & (par == 0)), ("odd-sum words", ne & (par == 1))):
    res[nm] = climb(A[m], B[m], rng); print(f"{nm}: {int(m.sum())} unequal pairs, identity chi-square {chi(np.arange(N), A[m], B[m]):.1f}, after the climb {res[nm]:.1f}  [{time.time() - t0:.0f}s]"); sys.stdout.flush()
m = ne & (par == 0); sh = []
for _ in range(8):
    Bs = rng.permutation(B[m]); k = A[m] != Bs; sh.append(climb(A[m][k], Bs[k], rng, restarts=4))
print(f"shuffled second runes (even-sum pairs, 8 times): {np.mean(sh):.1f} ± {np.std(sh):.1f} (largest {max(sh):.1f})  [{time.time() - t0:.0f}s]"); sys.stdout.flush()
# planted
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tw = text_words(os.path.join(ROOT, "data", "texts", "emerson_essays1.txt"))
for spn, sp in (("letters", plain_spell), ("runes", rune_spell)):
    pl = []
    for trial in range(4):
        PI = rng.permutation(N); a_, b_ = [], []; k0 = int(rng.integers(0, 40000))
        for x in tw[k0:]:
            x = list(sp(x))
            if len(x) < 6: continue
            key = rng.integers(0, N, 5); y = [int(PI[(v + key[j % 5]) % N]) for j, v in enumerate(x)]
            for j in range(len(y) - 5):
                if y[j] != y[j + 5]: a_.append(y[j]); b_.append(y[j + 5])
            if len(a_) >= int(m.sum()): break
        pl.append(climb(np.array(a_), np.array(b_), rng, restarts=4))
    print(f"planted ({spn}, hidden alphabet, fresh added key per word and place, {int(m.sum())} pairs, 4 texts): {np.mean(pl):.1f} ± {np.std(pl):.1f} (smallest {min(pl):.1f})  [{time.time() - t0:.0f}s]"); sys.stdout.flush()
