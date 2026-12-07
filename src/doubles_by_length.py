"""Doubles by word length.  'Redo the word once if it has a double' predicts a surviving-double rate that
grows in proportion to the word length; a fixed per-pair leak predicts a flat rate.
A double is counted for the word that holds its second rune (so the pair across the break belongs to the
later word): a word of length L has L pairs."""
import sys
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.argv = ["x"]
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
Ly = CK.layout(); c = Ly["c"].astype(int); n = len(c); w = Ly["w"]; sec = Ly["sec"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L)
ws = np.add.reduceat(c, first); beta = ws % 2
dbl = np.zeros(n, int); dbl[1:] = c[1:] == c[:-1]
per_word = np.add.reduceat(dbl, first)               # doubles whose second rune is in the word (incl. the one across the break before it)
inside = per_word - dbl[first]
print("doubles in total:", dbl.sum(), "| words with at least one:", (per_word > 0).sum(), "| words with two or more:", (per_word > 1).sum())
print("\nlength: words, pairs, doubles, rate per pair; inside-word pairs only: pairs, doubles, rate")
rows = []
for lo, hi in ((1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 6), (7, 7), (8, 9), (10, 14)):
    m = (L >= lo) & (L <= hi); pairs = L[m].sum(); d = per_word[m].sum(); pin = (L[m] - 1).sum(); din = inside[m].sum()
    rows.append((L[m].mean(), pairs, d))
    print(f"  {lo}-{hi}: {m.sum():4d} words, {pairs:5d} pairs, {d:3d} doubles, {100 * d / pairs:.2f} % | inside {pin:5d}, {din:3d}, {100 * din / max(pin, 1):.2f} % | across the break before: {dbl[first[m]].sum()}/{m.sum()} = {100 * dbl[first[m]].mean():.2f} %")
# models: flat rate r0 per pair;  rate proportional to L (redo once);  fit by likelihood on words
tot_pairs = L.sum(); D = per_word.sum()
r0 = D / tot_pairs
# redo-once: a pair survives as a double with prob q * P(first attempt of that word had a double) ~ q * (1 - (1 - q)^L), q = 1/29
q = 1 / 29
exp_redo = (L * q * (1 - (1 - q) ** L))
print(f"\nflat leak: rate {100 * r0:.3f} % per pair.  Redo once (no free parameter): expected doubles {exp_redo.sum():.1f} (observed {D})")
def ll(rate_per_word):
    lam = np.maximum(rate_per_word, 1e-12); return float((per_word * np.log(lam) - lam).sum())
flat = L * r0; redo = exp_redo * D / exp_redo.sum()
print(f"Poisson log-likelihood per word: flat {ll(flat):.2f}, redo-once shape {ll(redo):.2f}  (difference {ll(redo) - ll(flat):+.2f} for redo)")
for lo, hi in ((1, 2), (3, 3), (4, 4), (5, 6), (7, 14)):
    m = (L >= lo) & (L <= hi)
    print(f"   length {lo}-{hi}: observed {per_word[m].sum():3d}; flat predicts {flat[m].sum():5.1f}; redo once predicts {redo[m].sum():5.1f} (unscaled {exp_redo[m].sum():5.1f})")
# the same split by kind
for kind, kn in ((0, "even-sum"), (1, "odd-sum")):
    for lo, hi in ((1, 3), (4, 5), (6, 14)):
        m = (L >= lo) & (L <= hi) & (beta == kind)
        print(f"   {kn} length {lo}-{hi}: {per_word[m].sum()} doubles in {L[m].sum()} pairs = {100 * per_word[m].sum() / L[m].sum():.2f} %")
# words with two doubles: redo-once predicts some; a per-pair leak predicts (D^2 / ...) few
lam = flat; p2 = (1 - np.exp(-lam) * (1 + lam)).sum()
print(f"\nwords with two or more doubles: observed {(per_word > 1).sum()}, flat leak predicts {p2:.2f}")
# trend test: correlation of double indicator per pair with the word length
Lp = np.repeat(L, L); x = dbl.astype(float)
r = np.corrcoef(Lp, x)[0, 1]; print(f"correlation of 'pair is a double' with the length of its word: {r:+.4f} (sd under no relation {1 / np.sqrt(n):.4f}, z {r * np.sqrt(n):+.1f})")
