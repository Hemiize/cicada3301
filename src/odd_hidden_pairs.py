"""Do odd-sum words hide the echo at other place pairs?  If an odd-sum word were a five-cycle word whose
runes were then moved inside the word, the equal pairs would not vanish, they would sit at other distances.
Count ALL equal pairs inside words (neighbours left out: the doubles rule), by kind of word, against the flat
rate 1/29 corrected for the doubles rule by simulation (random runes with the doubles deficit in the real layout).
Then per word length the table of place pairs (j1, j2) for odd-sum words.  Output: odd_hidden_pairs.txt"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, cumsum_key as CK
rng = np.random.default_rng(2)
Ly = CK.layout(); c = Ly["c"].astype(int); n = len(c); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; pos = np.arange(n) - first[wi]
NW = len(L)


def counts(x, beta):
    """equal pairs at distance d >= 2 inside words, by parity class and distance"""
    out = np.zeros((2, 14)); tot = np.zeros((2, 14))
    for d in range(2, 14):
        i = np.arange(n - d); i = i[wi[i] == wi[i + d]]
        b = beta[wi[i]]; eq = x[i] == x[i + d]
        for p in (0, 1):
            out[p, d] = eq[b == p].sum(); tot[p, d] = (b == p).sum()
    return out, tot


def null_text():
    x = np.empty(n, int); x[0] = rng.integers(29)
    for i in range(1, n):
        v = rng.integers(29)
        if v == x[i - 1] and rng.random() < 0.81:
            v = rng.integers(29)
        x[i] = v
    return x


beta = np.add.reduceat(c, first) % 2
obs, tot = counts(c, beta)
sim = []
for _ in range(300):
    x = null_text(); b = np.add.reduceat(x, first) % 2
    o, t = counts(x, b); sim.append((o.sum(1), (o / np.maximum(t, 1))))
simtot = np.array([s[0] for s in sim])
print("equal pairs at distance 2-13 inside words (all distances together)")
for p, nm in ((0, "even-sum"), (1, "odd-sum")):
    print(f"  {nm}: {int(obs[p].sum())} of {int(tot[p].sum())} pairs; flat 1/29 gives {tot[p].sum()/29:.1f}; random texts {simtot[:, p].mean():.1f} +- {simtot[:, p].std():.1f}; z {(obs[p].sum() - simtot[:, p].mean()) / simtot[:, p].std():+.2f}")
    print("     by distance 2..13: " + " ".join(f"{int(obs[p, d])}/{int(tot[p, d])}" for d in range(2, 14)))
print("  even-sum without distance 5:", int(obs[0].sum() - obs[0, 5]), "of", int(tot[0].sum() - tot[0, 5]), "flat", round((tot[0].sum() - tot[0, 5]) / 29, 1))
print("  odd-sum without distance 5:", int(obs[1].sum() - obs[1, 5]), "of", int(tot[1].sum() - tot[1, 5]), "flat", round((tot[1].sum() - tot[1, 5]) / 29, 1))
# per length, place-pair table for odd-sum words: largest cells
print("\nodd-sum words, place pairs (j1, j2), j2 - j1 >= 2: cells with the most equal pairs per length")
allz = []
for l in range(6, 13):
    idx = np.where((L == l) & (beta == 1))[0]
    if len(idx) < 20: continue
    M = np.array([c[first[k]:first[k] + l] for k in idx])
    cells = []
    for a in range(l):
        for b2 in range(a + 2, l):
            e = int((M[:, a] == M[:, b2]).sum()); cells.append((e, a, b2))
    cells.sort(reverse=True); exp = len(idx) / 29
    allz += [(e - exp) / np.sqrt(exp) for e, a, b2 in cells]
    print(f"  L={l} ({len(idx)} words, expected {exp:.1f} per cell): " + ", ".join(f"({a},{b2}) {e}" for e, a, b2 in cells[:6]))
allz = np.array(allz); print(f"  {len(allz)} cells: z mean {allz.mean():+.2f}, sd {allz.std():.2f}, max {allz.max():+.2f}")
print("\neven-sum words, the same (the five-apart cells should lead):")
for l in range(6, 13):
    idx = np.where((L == l) & (beta == 0))[0]
    if len(idx) < 20: continue
    M = np.array([c[first[k]:first[k] + l] for k in idx])
    cells = sorted(((int((M[:, a] == M[:, b2]).sum()), a, b2) for a in range(l) for b2 in range(a + 2, l)), reverse=True)
    print(f"  L={l} ({len(idx)} words, expected {len(idx)/29:.1f} per cell): " + ", ".join(f"({a},{b2}) {e}" for e, a, b2 in cells[:6]))
