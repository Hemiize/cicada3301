"""How do hot pairs agree: single places or whole prefixes?  For pairs of even-sum words inside the hot
segments (exact-place MAP, G >= 5), count the places 0-4 at which they agree, and whether the agreement is a
common prefix (places 0..k-1 all equal).  Compare with (a) permuted text (same segments) and (b) English
(letter spelling, words of the same lengths drawn from ~12 consecutive kept words) under one key per place."""
import sys, os; sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from agh_common import *

rng = np.random.default_rng(17)
TXT = [(1940, 1955), (2353, 2390), (1164, 1177), (1693, 1720), (96, 110), (277, 294), (850, 858), (390, 408), (2872, 2891)]
SEGS = [(int(np.searchsorted(ev, a)), int(np.searchsorted(ev, b, side="right"))) for a, b in TXT]
Ls = np.array([len(x) for x in EW])


def prof(groups):
    h = np.zeros(6); pre = np.zeros(6)
    for S in groups:
        for i in range(len(S)):
            for j in range(i + 1, len(S)):
                x, y = S[i], S[j]; m = min(len(x), len(y), 5)
                k = sum(x[q] == y[q] for q in range(m)); h[k] += 1
                p = 0
                while p < m and x[p] == y[p]: p += 1
                pre[p] += 1
    return h, pre


def permute(words):
    out = list(words)
    for l in np.unique(Ls):
        ix = np.flatnonzero(Ls == l); p = rng.permutation(ix)
        for i, j in zip(ix, p): out[i] = words[j]
    return out


real = prof([EW[a:b] for a, b in SEGS])
nul = [prof([W[a:b] for a, b in SEGS]) for W in (permute(EW) for _ in range(400))]
nh = np.array([n[0] for n in nul]); npre = np.array([n[1] for n in nul])
eng = english_words(); SRC = [x for x in (pspell(wd) for wd in eng["emerson"] + eng["mabinogion"]) if x]
eh = np.zeros(6); ep = np.zeros(6); R = 300; e3 = []
for r in range(R):
    gs = []
    for a, b in SEGS:
        st = int(rng.integers(0, len(SRC) - 800)); pool = SRC[st:st + 800]; S = []
        for s in range(a, b):
            c_ = [x for x in pool if len(x) == len(EW[s])]
            if c_: S.append(c_[0]); pool = pool[pool.index(c_[0]) + 1:]
        gs.append(S)
    h, p = prof(gs); eh += h / R; ep += p / R; e3.append(h[3:].sum())
print("pairs inside 9 hot segments (exact-place MAP, G >= 5), places 0-4")
print("number of agreeing places:   " + "  ".join(f"{k}: {real[0][k]:.0f} (perm {nh[:, k].mean():.1f} ± {nh[:, k].std():.1f}; English-under-key {eh[k]:.1f})" for k in range(4)))
print("length of common prefix:     " + "  ".join(f"{k}: {real[1][k]:.0f} (perm {npre[:, k].mean():.1f} ± {npre[:, k].std():.1f}; English {ep[k]:.1f})" for k in range(4)))
print("(English column: English words of the same lengths taken in order from a passage, all under one key per place: the rate a fully hot segment would show)")
e3 = np.array(e3)
print(f"pairs agreeing at 3 or more of places 0-4: real {real[0][3:].sum():.0f}; English-under-key {e3.mean():.1f} ± {e3.std():.1f}, share of English replicates with <= real: {np.mean(e3 <= real[0][3:].sum()):.3f}")
