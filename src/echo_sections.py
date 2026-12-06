"""Where does the five-apart echo live?
(1) per section: equal runes 5 apart inside one word, and all in-word lags 2..8.
(2) lag g x number of word breaks b between the two runes (does a break count as key places?).
(3) full table (c_j, c_j+5) for in-word pairs without the diagonal: any structure at all?"""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
from words2 import word_spans2
N = 29
rng = np.random.default_rng(5)
secs = []
for k in range(7, 16):
    c = np.array(lp.idx(S[k]))
    wid = np.zeros(len(c), dtype=np.int64)
    for n, (a, b) in enumerate(word_spans2(S[k])):
        wid[a:b] = n
    secs.append((k, c, wid))
print("(1) per section, in-word pairs at lag 5: equal / pairs, rate, z against 1/29")
tot = [0, 0]
for k, c, wid in secs:
    inw = wid[:-5] == wid[5:]
    m = int(((c[:-5] == c[5:]) & inw).sum()); n = int(inw.sum())
    tot[0] += m; tot[1] += n
    p = 1 / 29
    if n == 0:
        print(f"  section {k:2d}: runes {len(c):5d}  no pairs"); continue
    print(f"  section {k:2d}: runes {len(c):5d}  {m:3d} / {n:4d}  {100 * m / n:5.2f} %   z {(m - n * p) / np.sqrt(n * p * (1 - p)):+.2f}")
print(f"  all        : {tot[0]} / {tot[1]}  {100 * tot[0] / tot[1]:.2f} %")
# heterogeneity chi-square
obs = []; ns = []
for k, c, wid in secs:
    inw = wid[:-5] == wid[5:]
    obs.append(int(((c[:-5] == c[5:]) & inw).sum())); ns.append(int(inw.sum()))
obs = np.array(obs); ns = np.array(ns); pbar = obs.sum() / ns.sum()
ok = ns > 0; chi = (((obs[ok] - ns[ok] * pbar) ** 2) / (ns[ok] * pbar * (1 - pbar))).sum()
print(f"  heterogeneity chi-square {chi:.1f} on 8 degrees of freedom")
print()
print("(2) rate of equal runes at lag g with b word breaks between (percent; z); chance 3.45 %")
print("  g    b=0             b=1             b=2             b=3")
for g in range(2, 13):
    row = f" {g:2d} "
    for b in range(4):
        m = n = 0
        for k, c, wid in secs:
            sel = (wid[g:] - wid[:-g]) == b
            m += int(((c[:-g] == c[g:]) & sel).sum()); n += int(sel.sum())
        p = 1 / 29
        if n < 200:
            row += "      -         "; continue
        row += f"  {100 * m / n:5.2f} ({(m - n * p) / np.sqrt(n * p * (1 - p)):+4.1f})  "
    print(row)
print()
print("(3) table (c_j, c_j+5), in-word pairs, diagonal left out")
def table(pairs):
    T = np.zeros((N, N))
    for a, b in pairs:
        if a != b: T[a, b] += 1
    return T
def chi2(T):
    r = T.sum(1, keepdims=True); cc = T.sum(0, keepdims=True); n = T.sum()
    E = r * cc / n
    mask = ~np.eye(N, dtype=bool) & (E > 0)
    return (((T - E) ** 2) / np.where(E > 0, E, 1))[mask].sum()
pairs = []
for k, c, wid in secs:
    inw = wid[:-5] == wid[5:]
    pairs += list(zip(c[:-5][inw], c[5:][inw]))
real = chi2(table(pairs))
a = np.array([x for x, _ in pairs]); b = np.array([y for _, y in pairs])
null = []
for _ in range(2000):
    bb = rng.permutation(b)
    null.append(chi2(table(zip(a, bb))))
null = np.array(null)
print(f"  chi-square {real:.1f}; shuffled partners mean {null.mean():.1f} sd {null.std():.1f}; z {(real - null.mean()) / null.std():+.2f}")
for g in (2, 3, 4, 6, 7):
    pairs = []
    for k, c, wid in secs:
        inw = wid[:-g] == wid[g:]
        pairs += list(zip(c[:-g][inw], c[g:][inw]))
    r = chi2(table(pairs)); a = np.array([x for x, _ in pairs]); b = np.array([y for _, y in pairs])
    nl = np.array([chi2(table(zip(a, rng.permutation(b)))) for _ in range(500)])
    print(f"  lag {g}: z {(r - nl.mean()) / nl.std():+.2f}  ({len(pairs)} pairs)")
