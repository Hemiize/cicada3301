"""Are the 86 surviving doubles at structured positions?
 1. clustering: counts of doubles in windows (index of dispersion) and gap distribution
 2. index classes: is the position (global / section / page / line / clause / word index,
    0- or 1-based) prime, square, triangular, Fibonacci, or in a residue class mod 2..60
 3. distance from the nearest word / line / page / clause break
If the cipher were doubles-free and a block transposition created 19 % new neighbours,
the doubles would sit only at the block joins."""
import sys, os, math
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S

rng = np.random.default_rng(1)
N = 29


def scan(k):
    """Walk the transcription of section k; return arrays of per-rune indices."""
    text = S[k]
    idx_all = lp.idx(text)
    out = []
    sec = pg = ln = cl = wd = 0
    wn = pn = lnn = cn = 0
    j = 0
    runes = lp.RUNE_IDX
    for ch in text:
        if ch in runes:
            out.append((sec, pg, ln, cl, wd, wn, pn, lnn, cn))
            sec += 1; pg += 1; ln += 1; cl += 1; wd += 1; j += 1
        elif ch == '-':
            wd = 0; wn += 1
        elif ch in '.&$':
            wd = 0; cl = 0; cn += 1; wn += 1
        elif ch == '/':
            ln = 0; lnn += 1
        elif ch == '%':
            pg = 0; ln = 0; pn += 1; lnn += 1
    assert j == len(idx_all), (k, j, len(idx_all))
    return np.array(idx_all), np.array(out)


C, L, SEC = [], [], []
for k in range(7, 16):
    c, lay = scan(k)
    C.append(c); L.append(lay); SEC.append(np.full(len(c), k))
glob = np.concatenate(C)
lay = np.concatenate(L)
secid = np.concatenate(SEC)
start = np.concatenate([[True], secid[1:] != secid[:-1]])
dbl = np.concatenate([[False], glob[1:] == glob[:-1]]) & ~start      # second rune of a double
n = len(glob); nd = int(dbl.sum())
print(f"{n} runes, {nd} doubles")

# 1. clustering
pos = np.flatnonzero(dbl)
gaps = np.diff(pos)
print(f"\ngaps between doubles: mean {gaps.mean():.1f}, sd {gaps.std():.1f} (geometric: sd about mean), min {gaps.min()}, max {gaps.max()}")
for w in (50, 100, 200, 400, 800, 1600):
    cnt = np.add.reduceat(dbl.astype(int), np.arange(0, n - w + 1, w))[: n // w]
    sim = []
    for _ in range(2000):
        r = np.zeros(n, dtype=int); r[rng.choice(n, nd, replace=False)] = 1
        cc = np.add.reduceat(r, np.arange(0, n - w + 1, w))[: n // w]
        sim.append(cc.var() / cc.mean())
    sim = np.array(sim)
    d = cnt.var() / cnt.mean()
    print(f"window {w:5d}: dispersion {d:.2f}  (random {sim.mean():.2f} +- {sim.std():.2f}, p(greater) {np.mean(sim >= d):.3f})")

# 2. index classes
M = 14000
sieve = np.ones(M, dtype=bool); sieve[:2] = False
for i in range(2, int(M ** .5) + 1):
    if sieve[i]:
        sieve[i * i::i] = False
sq = np.zeros(M, dtype=bool); sq[np.arange(0, 119) ** 2] = True
tri = np.zeros(M, dtype=bool); tri[[t * (t + 1) // 2 for t in range(0, 166)]] = True
fib = np.zeros(M, dtype=bool); a, b = 0, 1
while a < M:
    fib[a] = True; a, b = b, a + b
names = ["section", "page", "line", "clause", "word", "word number", "page number", "line number", "clause number"]
cols = {"global": np.arange(n)}
for j, nm in enumerate(names):
    cols[nm] = lay[:, j]
print("\nshare of doubles at special indices (second rune of the pair), against the share of all runes")
worst = []
for nm, v in cols.items():
    for base in (0, 1):
        for shift, which in ((0, "second"), (-1, "first")):
            idx = v + base
            if shift:
                idx = np.concatenate([[0], idx[:-1]])
            for cname, mask in (("prime", sieve), ("square", sq), ("triangular", tri), ("Fibonacci", fib)):
                m = mask[idx]
                exp = m.mean() * nd; got = int(m[dbl].sum())
                sd = math.sqrt(max(exp * (1 - m.mean()), 1e-9))
                z = (got - exp) / sd
                worst.append((abs(z), f"{nm} index ({base}-based, {which} rune) {cname}: {got} of {nd}, expected {exp:.1f}, z = {z:+.1f}"))
worst.sort(reverse=True)
print(f"{len(worst)} tests; largest deviations:")
for z, t in worst[:8]:
    print("  ", t)

print("\nresidue classes mod m = 2..60, chi-square p-values (smallest shown)")
from math import lgamma
def chi_p(obs, exp):
    # Monte-Carlo p-value
    x = ((obs - exp) ** 2 / np.maximum(exp, 1e-9)).sum()
    pr = exp / exp.sum()
    sim = rng.multinomial(int(obs.sum()), pr, size=4000)
    xs = ((sim - exp) ** 2 / np.maximum(exp, 1e-9)).sum(axis=1)
    return x, float(np.mean(xs >= x))
res = []
for nm, v in cols.items():
    for m in range(2, 61):
        allc = np.bincount(v % m, minlength=m).astype(float)
        obs = np.bincount(v[dbl] % m, minlength=m).astype(float)
        exp = allc / allc.sum() * nd
        x, p = chi_p(obs, exp)
        res.append((p, f"{nm} mod {m}: chi2 {x:.1f}, p = {p:.4f}, counts {obs.astype(int).tolist() if m <= 12 else ''}"))
res.sort()
print(f"{len(res)} tests; expected smallest p about {1/len(res):.4f}")
for p, t in res[:8]:
    print("  ", t)

# 3. per-page and per-line counts
pn = lay[:, 6] + secid * 1000
pages, inv = np.unique(pn, return_inverse=True)
pc = np.bincount(inv, weights=dbl.astype(float)); psz = np.bincount(inv)
print("\ndoubles per page:", pc.astype(int).tolist())
print("page sizes      :", psz.tolist())
exp = psz / psz.sum() * nd
x, p = chi_p(pc, exp)
print(f"chi2 {x:.1f} on {len(pc) - 1} df, p = {p:.3f}")
