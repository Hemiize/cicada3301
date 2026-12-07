"""Does the hot key follow the five-cycle across words?  In the 13 hot stretches, runes of DIFFERENT words at
places q and q+5 (same class mod 5) agree at chance (agh_place_profile.txt), while inside one even-sum word
places q and q+5 agree at the English rate.  Planted control through the same selection: 13 stretches of 12
even-sum words replaced by English (letter spelling, every word kept with prob. 1/2) under
  M5   : five alphabets, place q and q+5 alike (what the inner echo suggests), or
  EXACT: a separate alphabet for every place (q and q+5 unrelated);
then windows of 8 even-sum words scored on same-place agreement (places 0-7) against the real-text
permutation null, windows above z = 4 joined to stretches, and the q-vs-q+5 cross-word count of the
selected stretches compared with its permutation null."""
import sys, os; sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from agh_common import *

rng = np.random.default_rng(55)
M = 8; PAD = -1; W = 8
Ls = np.array([len(x) for x in EW])
eng = english_words(); SRC = [x for x in (pspell(wd) for wd in eng["emerson"] + eng["mabinogion"]) if x]


def arr(words):
    X = np.full((len(words), M), PAD)
    for k, x in enumerate(words): X[k, :min(len(x), M)] = x[:M]
    return X


def permute(words):
    out = list(words); Ls = np.array([len(x) for x in words])
    for l in np.unique(Ls):
        ix = np.flatnonzero(Ls == l); p = rng.permutation(ix)
        for i, j in zip(ix, p): out[i] = words[j]
    return out


def win(Z):
    n = len(Z); tot = np.zeros(n - W + 1)
    for g in range(1, W):
        a, b = Z[:-g], Z[g:]; e = ((a == b) & (a != PAD) & (b != PAD)).sum(1).astype(float); cs = np.r_[0, np.cumsum(e)]
        tot += cs[np.arange(n - W + 1) + W - g] - cs[np.arange(n - W + 1)]
    return tot


def stretches(words, mu, sd, thr=4.0):
    z = (win(arr(words)) - mu) / sd; hot = np.zeros(len(words), bool)
    for s in np.flatnonzero(z > thr): hot[s:s + W] = True
    e = np.flatnonzero(np.diff(np.r_[0, hot.astype(int), 0])); return list(zip(e[::2], e[1::2]))


def tallies(words, segs):
    same = np.zeros(2); cyc = np.zeros(2)
    for a, b in segs:
        S = words[a:b]
        for i in range(len(S)):
            for j in range(i + 1, len(S)):
                x, y = S[i], S[j]
                for q in range(min(len(x), len(y), M)): same[1] += 1; same[0] += x[q] == y[q]
                for q in range(len(x)):
                    for q2 in range(q % P, len(y), P):
                        if q2 != q: cyc[1] += 1; cyc[0] += x[q] == y[q2]
    return same, cyc


def evaluate(words, mu, sd, label, nperm=150):
    segs = stretches(words, mu, sd)
    s, cy = tallies(words, segs)
    nul = [tallies(permute(words), segs) for _ in range(nperm)]
    ns = np.array([n[0][0] for n in nul]); nc = np.array([n[1][0] for n in nul])
    zs = (s[0] - ns.mean()) / ns.std(); zc = (cy[0] - nc.mean()) / nc.std()
    ratio = (cy[0] - nc.mean()) / cy[1] / max((s[0] - ns.mean()) / s[1], 1e-9)
    print(f"{label}: {len(segs)} stretches, {sum(b - a for a, b in segs)} words; same place {s[0]:.0f}/{s[1]:.0f} (null {ns.mean():.1f}, z {zs:+.1f}); q vs q+5 {cy[0]:.0f}/{cy[1]:.0f} (null {nc.mean():.1f} ± {nc.std():.1f}, z {zc:+.2f}); excess-rate ratio cyc/same {ratio:+.2f}")
    sys.stdout.flush()
    return zc, ratio


# real-text null for the window statistic
Z0 = arr(EW); nulls = np.array([win(arr(permute(EW))) for _ in range(300)]); mu = nulls.mean(0); sd = np.maximum(nulls.std(0), 1e-9)
real = evaluate(EW, mu, sd, "real text", nperm=500)
res = {"M5": [], "EXACT": []}
for rep in range(8):
    for model in ("M5", "EXACT"):
        words = list(EW); starts = rng.choice(np.arange(0, ne - 12, 24), 13, replace=False)
        for s0 in starts:
            st = int(rng.integers(0, len(SRC) - 60)); pw = [x for x in SRC[st:st + 60] if rng.random() < 0.5][:12]
            alph = [rng.permutation(N) for _ in range(P if model == "M5" else 16)]
            words[s0:s0 + 12] = [tuple(int(alph[(q % P) if model == "M5" else q][v]) for q, v in enumerate(x[:16])) for x in pw]
        res[model].append(evaluate(words, mu, sd, f"planted {model} rep {rep}"))
for m in res:
    a = np.array(res[m]); print(f"summary planted {m}: q vs q+5 z {a[:, 0].mean():+.2f} ± {a[:, 0].std():.2f}; ratio {a[:, 1].mean():+.2f} ± {a[:, 1].std():.2f}")
print(f"real: q vs q+5 z {real[0]:+.2f}; ratio {real[1]:+.2f}")
