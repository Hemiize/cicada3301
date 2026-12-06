"""The surviving doubles are 86 of 12,955 neighbour pairs = 1/151; 'allowed at one place in five'
would give 1/145 (89 expected).  Earlier residue tests counted runes only (global, section, page,
line, clause, word).  Here the position counter also advances on separators (laws W, V, X of
sep_law_sweep.py), per section and through sections 7-15, and the residues mod 2-60 of the doubles
are compared with the residues of all neighbour pairs (chi-square, p-value by simulation)."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from solved import S
import sep_law_sweep as SL
rng = np.random.default_rng(12)
rows = []
def scan(label, c, idx, starts):
    dbl = np.zeros(len(c), bool); dbl[1:] = c[1:] == c[:-1]
    dbl[starts] = False
    ok = np.ones(len(c), bool); ok[starts] = False
    nd = int(dbl.sum())
    for m in range(2, 61):
        r = idx % m
        tot = np.bincount(r[ok], minlength=m).astype(float); obs = np.bincount(r[dbl], minlength=m).astype(float)
        e = tot * nd / tot.sum(); x = ((obs - e) ** 2 / e).sum()
        rows.append((x, m, label, nd, obs.max(), int(obs.argmax()), e.max()))
for law in "WVX":
    c, idx, _ = SL.DATA[0]
    # section starts inside the pooled text
    starts = np.cumsum([0] + [len(SL.DATA[k][0]) for k in SL.SS.SECS[:-1]]) if len(SL.SS.SECS) > 1 else np.array([0])
    scan(f"law {law}, sections 7-15 as one text", c, idx[law], np.array([0]))
    cs = []; ii = []; st = []; pos = 0
    for k in SL.SS.SECS:
        ck, ik, _ = SL.DATA[k]; cs.append(ck); ii.append(ik[law]); st.append(pos); pos += len(ck)
    scan(f"law {law}, restarting per section", np.concatenate(cs), np.concatenate(ii), np.array(st))
# null distribution of the largest chi-square z over all 59 moduli x 6 countings: shuffle which pairs are doubles
def zof(x, m): return (x - (m - 1)) / np.sqrt(2 * (m - 1))
best = sorted(rows, key=lambda r: -zof(r[0], r[1]))
print(f"{len(rows)} tests (6 countings x moduli 2-60); largest standardised chi-square:")
for x, m, label, nd, omax, oarg, emax in best[:8]:
    print(f"   z {zof(x, m):+.2f}  mod {m:2d}  {label}: fullest class {oarg} holds {omax:.0f} of {nd} doubles")
print("mod 5 in detail:")
for x, m, label, nd, omax, oarg, emax in rows:
    if m == 5: print(f"   {label}: chi-square {x:.1f} (4 df), fullest class {oarg}: {omax:.0f} of {nd}")
# simulation of the maximum for one counting
c, idx, _ = SL.DATA[0]; n = len(c); sims = []
for _ in range(300):
    d = np.zeros(n, bool); d[rng.choice(np.arange(1, n), 86, replace=False)] = True; mx = -9
    for m in range(2, 61):
        r = idx["W"] % m; tot = np.bincount(r[1:], minlength=m).astype(float); obs = np.bincount(r[d], minlength=m).astype(float)
        e = tot * 86 / tot.sum(); mx = max(mx, zof(((obs - e) ** 2 / e).sum(), m))
    sims.append(mx)
print(f"largest z over the 59 moduli for 86 random places (300 trials): median {np.median(sims):.2f}, 95 % point {np.percentile(sims, 95):.2f}")
