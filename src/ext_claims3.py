"""Recount of outside claims from the second source pass (sources_map3.md).
(a) aldegonde: in clauses of 3+ words the last word is short (z -4.31) and the first long (+2.08).
(b) pastebin / relikd: period 13 at the very end (last 76 runes: 13 equal pairs 13 apart against 6.4).
(c) pastebin: 31 of 167 clauses have a prime Gematria sum (expected 21.7); one clause sums to 1,033.
(d) aldegonde: 17 repeated words, all of three runes (shuffle floor 11.1 +- 3.4)."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
N = 29
Ly = CK.layout(); c = Ly["c"].astype(int); n = len(c); w = Ly["w"]; cl = Ly["cl"]; sec = Ly["sec"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L)
wcl = cl[first]; rng = np.random.default_rng(2)
PR = np.array(lp.PRIME)
# (a)
ids = [np.flatnonzero(wcl == k) for k in np.unique(wcl)]; ids = [x for x in ids if len(x) >= 3]


def edge(Lx):
    return np.mean([Lx[x[0]] for x in ids]), np.mean([Lx[x[-1]] for x in ids]), np.mean([Lx[x[1]] for x in ids]), np.mean([Lx[x[-2]] for x in ids])


real = np.array(edge(L)); sh = []
for _ in range(4000):
    Lx = L.copy()
    for x in ids: Lx[x] = rng.permutation(Lx[x])
    sh.append(edge(Lx))
sh = np.array(sh); z = (real - sh.mean(0)) / sh.std(0)
print(f"(a) {len(ids)} clauses with 3+ words; mean length first / last / second / last but one word: {real.round(2)}; shuffled inside the clause {sh.mean(0).round(2)} +- {sh.std(0).round(2)}; z {z.round(2)}")
ids2 = [x for x in ids if len(x) >= 3 and len(x) <= 12]
print(f"    last word shorter than the mean of its clause in {sum(L[x[-1]] < L[x].mean() for x in ids)} of {len(ids)} clauses; first word longer in {sum(L[x[0]] > L[x].mean() for x in ids)}")
# (b)
def eqlag(x, d): return int((x[:-d] == x[d:]).sum())
for tail in (76, 308):
    x = c[-tail:]; row = [(d, eqlag(x, d), (tail - d) / N) for d in range(2, 41)]
    zz = [(e - m) / np.sqrt(m) for d, e, m in row]; b = int(np.argmax(zz))
    print(f"(b) last {tail} runes: 13 apart {eqlag(x, 13)} equal pairs of {tail - 13} (chance {(tail - 13) / N:.1f}); largest of lags 2-40: lag {row[b][0]} with {row[b][1]} (z {zz[b]:+.1f})")
    cnt = np.array([eqlag(c[s:s + tail], 13) for s in range(0, n - tail, 7)]); print(f"    all windows of {tail} runes, lag 13: mean {cnt.mean():.1f}, largest {cnt.max()}, share >= the last window {np.mean(cnt >= eqlag(x, 13)):.3f}")
x = c[-76:]; print("    by period 13 on the last 76 runes, IoC x 29 of the 13 columns:", round(float(np.mean([(lambda v: (np.bincount(v, minlength=N) * (np.bincount(v, minlength=N) - 1)).sum() / (len(v) * (len(v) - 1)) * N)(x[k::13]) for k in range(13)])), 2), "; other periods 2-20:", " ".join(f"{p}:{np.mean([(lambda v: (np.bincount(v, minlength=N) * (np.bincount(v, minlength=N) - 1)).sum() / (len(v) * (len(v) - 1)) * N)(x[k::p]) for k in range(p)]):.2f}" for p in range(2, 21)))
# (c)
sieve = np.ones(200000, bool); sieve[:2] = False
for i in range(2, 450):
    if sieve[i]: sieve[i * i::i] = False
cid = np.unique(cl); sums = np.array([PR[c[cl == k]].sum() for k in cid]); npr = int(sieve[sums].sum())
nul = []
for _ in range(2000):
    y = rng.permutation(c); nul.append(int(sieve[np.array([PR[y[cl == k]].sum() for k in cid])].sum()))
nul = np.array(nul); print(f"(c) clauses {len(cid)}; prime Gematria sums {npr}; runes shuffled over the text {nul.mean():.1f} +- {nul.std():.1f} (share >= real {np.mean(nul >= npr):.3f}); clauses summing to 1,033: {int((sums == 1033).sum())}, to 3,301: {int((sums == 3301).sum())}")
wsum = np.array([PR[c[first[k]:first[k] + L[k]]].sum() for k in range(nw)]); print(f"    words with a prime Gematria sum: {int(sieve[wsum].sum())} of {nw}; shuffled runes: ", end="")
nulw = []
for _ in range(300):
    y = rng.permutation(c); nulw.append(int(sieve[np.add.reduceat(PR[y], first)].sum()))
print(f"{np.mean(nulw):.1f} +- {np.std(nulw):.1f}")
# (d)
from collections import Counter
words = [tuple(c[first[k]:first[k] + L[k]]) for k in range(nw)]
def reps(ws):
    cn = Counter(ws); return {ln: sum(v * (v - 1) // 2 for wd, v in cn.items() if len(wd) == ln) for ln in range(2, 8)}
r = reps(words); nulr = []
for _ in range(300):
    y = c.copy()
    for ln in range(2, 8):
        idx = np.concatenate([np.arange(first[k], first[k] + ln) for k in np.flatnonzero(L == ln)]); y[idx] = rng.permutation(y[idx])
    nulr.append(reps([tuple(y[first[k]:first[k] + L[k]]) for k in range(nw)]))
print("(d) pairs of identical words by length: " + ", ".join(f"{ln}: {r[ln]} (shuffled {np.mean([q[ln] for q in nulr]):.1f} +- {np.std([q[ln] for q in nulr]):.1f})" for ln in range(2, 8)))
