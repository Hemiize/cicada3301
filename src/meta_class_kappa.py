"""Is the key a function of position coordinates?  Runes are grouped by one or two
position coordinates (index in section / page / line / clause / word, counted from the
start or the end, word length, running numbers of word / line / clause / page, each also
reduced mod 2..40).  Inside a class a key that depends only on those coordinates is
constant, so cipher runes would coincide 1.7 times as often as chance.
z = (coincidences - pairs/29) / sqrt(pairs * 28 / 841)."""
import sys, os, itertools
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S

N = 29
cols = {}
runes = []
names = ["sec", "pos in section", "pos in page", "pos in line", "pos in clause", "pos in word",
         "word no (section)", "word no (page)", "word no (line)", "word no (clause)", "line no (page)", "line no (section)",
         "clause no (section)", "page no (section)", "word no (global)", "pos global"]
rows = []
gw = gp = 0
for k in range(7, 16):
    text = S[k]
    ps = pp = pl = pc = pw = 0
    ws = wp = wl = wc = 0
    lnp = lns = cs = pg = 0
    prev_sep = True
    for ch in text:
        if ch in lp.RUNE_IDX:
            rows.append([k, ps, pp, pl, pc, pw, ws, wp, wl, wc, lnp, lns, cs, pg, gw, gp])
            runes.append(lp.RUNE_IDX[ch])
            ps += 1; pp += 1; pl += 1; pc += 1; pw += 1; gp += 1
            prev_sep = False
        else:
            if ch in "-.&$" and not prev_sep:
                pw = 0; ws += 1; wp += 1; wl += 1; wc += 1; gw += 1; prev_sep = True
            if ch in ".&$":
                pc = 0; wc = 0; cs += 1
            if ch == "/":
                pl = 0; wl = 0; lnp += 1; lns += 1
                # a word may continue over a line break: do not reset pw
            if ch == "%":
                pp = 0; pl = 0; wp = 0; wl = 0; lnp = 0; lns += 1; pg += 1
rows = np.array(rows); c = np.array(runes)
for j, nm in enumerate(names):
    cols[nm] = rows[:, j]
# word length and position from the end of the word
wid = cols["word no (global)"]
wlen = np.bincount(wid)[wid]
cols["word length"] = wlen
cols["pos from word end"] = wlen - 1 - cols["pos in word"]
for nm, key in (("pos from line end", cols["line no (section)"] + 1000 * cols["sec"]), ("pos from page end", cols["page no (section)"] + 1000 * cols["sec"]),
                ("pos from clause end", cols["clause no (section)"] + 1000 * cols["sec"]), ("pos from section end", cols["sec"])):
    _, inv = np.unique(key, return_inverse=True)
    ln = np.bincount(inv)[inv]
    first = np.zeros(len(inv), dtype=np.int64)
    start = {}
    posn = np.zeros(len(inv), dtype=np.int64)
    cnt = {}
    for i, g in enumerate(inv):
        posn[i] = cnt.get(g, 0); cnt[g] = posn[i] + 1
    cols[nm] = ln - 1 - posn
print(len(c), "runes;", len(cols), "coordinates")


def z_of(cls):
    _, inv = np.unique(cls, return_inverse=True)
    m = inv.max() + 1
    nk = np.bincount(inv, minlength=m).astype(np.float64)
    pairs = (nk * (nk - 1) / 2).sum()
    if pairs < 3000:
        return None
    h = np.bincount(inv * N + c, minlength=m * N).astype(np.float64)
    co = (h * (h - 1) / 2).sum()
    return (co - pairs / N) / np.sqrt(pairs * 28 / 841), pairs


res = []
single = {}
for nm, v in cols.items():
    single[nm] = v
    for m in list(range(2, 41)) + [58, 59, 61, 87]:
        if v.max() >= m:
            single[f"{nm} mod {m}"] = v % m
for nm, v in single.items():
    r = z_of(v)
    if r:
        res.append((r[0], nm, r[1]))
base = {nm: v for nm, v in cols.items()}
for m in (29,):
    for nm, v in cols.items():
        if v.max() >= m:
            base[f"{nm} mod {m}"] = v % m
keys = list(base)
for a, b in itertools.combinations(keys, 2):
    r = z_of(base[a] * 100003 + base[b])
    if r:
        res.append((r[0], f"({a}, {b})", r[1]))
# sums and differences of two coordinates mod 29 (diagonal keys)
for a, b in itertools.combinations(list(cols), 2):
    for sg, sn in ((1, "+"), (-1, "-")):
        r = z_of((cols[a] + sg * cols[b]) % N)
        if r:
            res.append((r[0], f"({a} {sn} {b}) mod 29", r[1]))
res.sort(reverse=True)
print(len(res), "class definitions tested; a key that depends only on the coordinates gives z of 0.7 * sqrt(pairs / 29)")
print("largest z:")
for z, nm, pairs in res[:12]:
    print(f"  z = {z:+5.2f}  pairs {int(pairs):9d}  expected for a hit {0.7 * np.sqrt(pairs / 29):6.1f}   {nm}")
print("smallest z:")
for z, nm, pairs in res[-4:]:
    print(f"  z = {z:+5.2f}  pairs {int(pairs):9d}  {nm}")
