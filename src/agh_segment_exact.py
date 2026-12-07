"""Variant of agh_segment / agh_boundaries: hot words share alphabets by EXACT place from the word start
(place q of one word with place q of another), while inside a word places q and q+5 keep their echo.
Compare the total evidence (log-sum over all segmentations, PEN per segment) with the mod-5 model, each
against its own permutation null, and list the MAP segments of the exact model."""
import sys, os, math; sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agh_segcore import *
import agh_segcore as SCO
from scipy.special import logsumexp

PEN = 7.0


def gain_exact(words, alpha=ALPHA, gmax=GMAX):
    ne_ = len(words); Gm = np.zeros((ne_, gmax + 1))
    for e in range(ne_):
        x = words[e]
        for q, v in enumerate(x):
            t = q % P; a = alpha[t]
            ns = sum(1 for q2 in range(t, q, P) if x[q2] == v); nt = len(range(t, q, P))
            base = math.log(ns + a / N) - math.log(nt + a)
            n_s, n_t = ns, nt
            for g in range(1, gmax + 1):
                if e - g < 0: break
                y = words[e - g]
                if len(y) > q: n_t += 1; n_s += (y[q] == v)
                Gm[e, g] += math.log(n_s + a / N) - math.log(n_t + a) - base
    return Gm


def logZ(G):
    n = G.shape[0]; Lm = G.shape[1] - 1; F = np.full(n + 1, -np.inf); F[0] = 0.0
    for b in range(1, n + 1):
        terms = [F[b - 1]] + [F[b - l] + G[b - l, l] - PEN for l in range(2, min(Lm, b) + 1)]
        F[b] = logsumexp(terms)
    return F[n]


if __name__ == "__main__":
    for name, gf in (("mod-5 classes", gain_matrix), ("exact place", gain_exact)):
        G = seg_gains(gf(EW)); z = logZ(G)
        nz = [logZ(seg_gains(gf(permute(EW)))) for _ in range(40)]
        print(f"{name}: log evidence {z:.2f}; null {np.mean(nz):.2f} ± {np.std(nz):.2f}; z {(z - np.mean(nz)) / np.std(nz):+.2f}"); sys.stdout.flush()
        if name == "exact place":
            segs = best_segments(G, 4.0)
            for a, b, g in sorted(segs, key=lambda s: -s[2])[:12]:
                print(f"   text words {ev[a]}..{ev[b - 1]} (section {wsec[ev[a]]}), {b - a} even-sum words, G {g:.1f}")
