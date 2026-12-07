"""Inside the hot segments: (1) agreement between different words at the same place q versus at places
q and q+5 (same class mod 5, different place) -- does the hot key follow the five-cycle of the inner echo?
(2) per-place agreement profile compared with English (letter spelling and rune spelling, half the words kept)
under one key per place.  Null for (1): even-sum words permuted among same-length slots."""
import sys, os; sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from agh_common import *

rng = np.random.default_rng(77)
TXT = [(93, 113), (283, 297), (389, 408), (779, 794), (849, 858), (1158, 1179), (1539, 1552), (1692, 1706), (1937, 1956), (2120, 2135), (2349, 2372), (2779, 2790), (2873, 2888)]
SEGS = [(int(np.searchsorted(ev, a)), int(np.searchsorted(ev, b, side="right"))) for a, b in TXT]   # the 13 stretches of the sliding-window scan (selected on same-place counts only)
Ls = np.array([len(x) for x in EW])


def permute(words):
    out = list(words)
    for l in np.unique(Ls):
        ix = np.flatnonzero(Ls == l); p = rng.permutation(ix)
        for i, j in zip(ix, p): out[i] = words[j]
    return out


def tallies(words, segs):
    same = np.zeros((2, 12)); cyc = np.zeros(2)   # [equal, total]
    for a, b in segs:
        S = words[a:b]
        for i in range(len(S)):
            for j in range(i + 1, len(S)):
                x, y = S[i], S[j]
                for q in range(min(len(x), len(y))):
                    if q < 12: same[1, q] += 1; same[0, q] += x[q] == y[q]
                for q in range(len(x)):
                    for q2 in range(q % P, len(y), P):
                        if q2 != q: cyc[1] += 1; cyc[0] += x[q] == y[q2]
    return same, cyc


s, cy = tallies(EW, SEGS)
nul = [tallies(permute(EW), SEGS) for _ in range(500)]
ns = np.array([n[0][0] for n in nul]); nc = np.array([n[1][0] for n in nul])
print("the 13 hot stretches of the sliding-window scan (selected on same-place agreement, so only the q vs q+5 count is unbiased):")
print(f"   same place, places 0-4 : {s[0, :5].sum():.0f} of {s[1, :5].sum():.0f}; null {ns[:, :5].sum(1).mean():.1f} ± {ns[:, :5].sum(1).std():.1f}")
print(f"   same place, places 5+  : {s[0, 5:].sum():.0f} of {s[1, 5:].sum():.0f}; null {ns[:, 5:].sum(1).mean():.1f} ± {ns[:, 5:].sum(1).std():.1f}")
print(f"   same class mod 5, different place (q vs q+-5, +-10): {cy[0]:.0f} of {cy[1]:.0f}; null {nc.mean():.1f} ± {nc.std():.1f}")
print("   per place q: equal / pairs (null mean): " + "  ".join(f"{q}: {s[0, q]:.0f}/{s[1, q]:.0f} ({ns[:, q].mean():.1f})" for q in range(8)))

# English profile
eng = english_words()
for spell, fn in (("letter", pspell), ("rune", lambda wd: tuple(rune_spell(wd)) if wd else None)):
    src = []
    for wd in eng["emerson"][:60000]:
        try: x = fn(wd)
        except Exception: x = None
        if x: src.append(x)
    eq = np.zeros(8); tot = np.zeros(8); cyc = np.zeros(2)
    for r in range(600):
        n = sizes = 10
        st = int(rng.integers(0, len(src) - 40)); S = [x for x in src[st:st + 40] if rng.random() < 0.5][:10]
        for i in range(len(S)):
            for j in range(i + 1, len(S)):
                x, y = S[i], S[j]
                for q in range(min(len(x), len(y), 8)): tot[q] += 1; eq[q] += x[q] == y[q]
                for q in range(len(x)):
                    for q2 in range(q % P, len(y), P):
                        if q2 != q: cyc[1] += 1; cyc[0] += x[q] == y[q2]
    print(f"English ({spell} spelling, 10 of ~20 consecutive words) same-place agreement per place %: " + "  ".join(f"{q}: {100 * eq[q] / tot[q]:.1f}" for q in range(8)) + f";  same class other place {100 * cyc[0] / cyc[1]:.1f} %")
print("real hot segments same-place agreement per place %: " + "  ".join(f"{q}: {100 * s[0, q] / max(s[1, q], 1):.1f}" for q in range(8)) + f";  same class other place {100 * cy[0] / cy[1]:.1f} %  (chance about 3.45 %)")
