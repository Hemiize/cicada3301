"""Simulated annealing for perm_step_climb (the plain climb does not find a planted g).
Usage: perm_step_anneal.py letters|runes control|noise|real steps seed"""
import sys, os, time, math
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_a = sys.argv; sys.argv = ["x"]
import perm_step_climb as P
sys.argv = _a
from words2 import plain_spell, rune_spell, text_words
N = 29


def anneal(D, T, rng, steps, T0=6.0, T1=0.15, label="", t0=None):
    g = rng.permutation(N); s = P.score(g, D, T); best = s; bg = g.copy()
    for it in range(steps):
        temp = T0 * (T1 / T0) ** (it / steps)
        old = g.copy()
        if rng.random() < 0.7:
            a, b = rng.choice(N, 2, replace=False); g[a], g[b] = g[b], g[a]
        else:
            a, b, c = rng.choice(N, 3, replace=False); g[a], g[b], g[c] = old[b], old[c], old[a]
        s2 = P.score(g, D, T)
        if s2 >= s or rng.random() < math.exp((s2 - s) / temp):
            s = s2
            if s > best: best = s; bg = g.copy()
        else:
            g[:] = old
        if (it + 1) % (steps // 20) == 0:
            print(f"   {label} step {it + 1}: current {s:+.1f}, best {best:+.1f}, temperature {temp:.2f}  [{time.time() - t0:.0f}s]"); sys.stdout.flush()
    return bg, best


if __name__ == "__main__":
    spelling, what, steps, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    t0 = time.time(); rng = np.random.default_rng(seed)
    D = P.Dict(spelling); cw = P.cipher_words(); lens = [len(w) for w in cw]
    if what == "control":
        spell = plain_spell if spelling == "letters" else rune_spell
        pw = [list(spell(w)) for w in text_words(os.path.join(P.ROOT, "data", "texts", "emerson_essays1.txt"))[6000:10000]]
        pw = [x for x in pw if P.LMIN <= len(x) <= P.LMAX][:len(cw)]
        gt = np.random.default_rng(99).permutation(N); T = P.Text(P.encipher(pw, gt, np.random.default_rng(98)))
        print(f"planted g: score at the truth {P.score(gt, D, T):+.1f}")
    elif what == "noise":
        T = P.Text(P.nodouble_noise(lens, np.random.default_rng(97)))
    else:
        T = P.Text(cw)
    g, s = anneal(D, T, rng, steps, label=what, t0=t0)
    print(f"{what} ({spelling}, seed {seed}, {steps} steps): best {s:+.1f}   g = {P.show(g)}")
    if what == "control": print(f"   images of the planted g recovered: {int((g == gt).sum())} of {N}")
