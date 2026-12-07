"""Is the layout itself the key?  If the key value of a rune is a function of its place in the
layout (length of its word and place in it, the neighbouring words' lengths, place in the line,
word number in the clause ...), all runes in one layout class share one substitution and their
counts are as uneven as English (index of coincidence about 1.7 x flat).  Rune counts pooled over
all word lengths are flat, but a key depending on length AND place would hide in the pool.
Statistic per class function: sum over classes of the chi-square of the rune counts in the class
against the overall counts, compared with 300 shuffles of the runes.  Runes and non-zero steps."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from solved import S
from words2 import word_spans2
rng = np.random.default_rng(12)
N = 29
R = []; F = {k: [] for k in ("len,place", "len,place from end", "place,place from end", "prev len,place", "next len,place", "prev len,len", "len,next len (first rune)", "line length,place in line",
                              "place in line", "place from line end", "word number in clause,place", "words left in clause,place", "word number in line,place", "len,place,prev len", "runes since stop (to 40)",
                              "len only", "clause length in words,len")}
for k in range(7, 16):
    t = S[k]; r = lp.idx(t); sp = word_spans2(t); n = len(r)
    # line structure and stops
    line_of = np.zeros(n, int); pos_in_line = np.zeros(n, int); ri = 0; ln = 0; pl = 0; stops = set()
    for ch in t:
        if ch in lp.RUNE_IDX:
            line_of[ri] = ln; pos_in_line[ri] = pl; ri += 1; pl += 1
        elif ch == "/":
            ln += 1; pl = 0
        elif ch == ".":
            stops.add(ri)
    ll = np.bincount(line_of); line_len = ll[line_of]
    # clause structure
    cw = []; cur = []
    for wi, (a, b) in enumerate(sp):
        cur.append(wi)
        if b in stops:
            cw.append(cur); cur = []
    if cur:
        cw.append(cur)
    wnum = {}; wleft = {}; clen = {}
    for cl in cw:
        for i, wi in enumerate(cl):
            wnum[wi] = i; wleft[wi] = len(cl) - 1 - i; clen[wi] = len(cl)
    since = 0; last_line = -1; wl = 0
    for wi, (a, b) in enumerate(sp):
        L = b - a; pv = sp[wi - 1][1] - sp[wi - 1][0] if wi else 0; nx = sp[wi + 1][1] - sp[wi + 1][0] if wi + 1 < len(sp) else 0
        if line_of[a] != last_line:
            wl = 0; last_line = line_of[a]
        if wnum[wi] == 0:
            since = 0
        for j in range(L):
            i = a + j; R.append(r[i]); c = min(L, 12); cj = min(j, 9)
            F["len,place"].append(c * 100 + cj); F["len,place from end"].append(c * 100 + min(L - 1 - j, 9)); F["place,place from end"].append(cj * 100 + min(L - 1 - j, 9))
            F["prev len,place"].append(min(pv, 10) * 100 + cj); F["next len,place"].append(min(nx, 10) * 100 + cj); F["prev len,len"].append(min(pv, 10) * 100 + c)
            F["len,next len (first rune)"].append(c * 100 + min(nx, 10) if j == 0 else -1)
            F["line length,place in line"].append(line_len[i] * 100 + pos_in_line[i]); F["place in line"].append(pos_in_line[i]); F["place from line end"].append(line_len[i] - 1 - pos_in_line[i])
            F["word number in clause,place"].append(min(wnum[wi], 12) * 100 + cj); F["words left in clause,place"].append(min(wleft[wi], 12) * 100 + cj); F["word number in line,place"].append(min(wl, 8) * 100 + cj)
            F["len,place,prev len"].append(min(L, 8) * 10000 + min(j, 7) * 100 + min(pv, 8)); F["runes since stop (to 40)"].append(since if since < 40 else -1)
            F["len only"].append(c); F["clause length in words,len"].append(min(clen[wi], 30) * 100 + c)
            since += 1
        wl += 1
R = np.array(R)
dstep = np.zeros(len(R), int); dstep[1:] = (R[1:] - R[:-1]) % N


def stat(sym, cls, ok):
    sym = sym[ok]; cls = cls[ok]
    u, inv = np.unique(cls, return_inverse=True); col = np.bincount(sym, minlength=N).astype(float) / len(sym)
    t = np.bincount(inv * N + sym, minlength=len(u) * N).reshape(len(u), N).astype(float); row = t.sum(1)
    keep = row >= 30
    ex = row[keep, None] * col[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.where(ex > 0, (t[keep] - ex) ** 2 / ex, 0).sum()
    return x, int(keep.sum())


print(f"{'layout class':34s} {'classes':>7s}   runes: chi-square, shuffled, z      steps: chi-square, shuffled, z")
zs = []
for nm, v in F.items():
    cls = np.array(v); line = f"{nm:34s}"
    for sym, base_ok in ((R, cls >= 0), (dstep, (cls >= 0) & (dstep > 0))):
        x, nc = stat(sym, cls, base_ok)
        sims = []
        idx = np.nonzero(base_ok)[0]
        for _ in range(300):
            s2 = sym.copy(); s2[idx] = rng.permutation(sym[idx]); sims.append(stat(s2, cls, base_ok)[0])
        z = (x - np.mean(sims)) / np.std(sims); zs.append(z)
        line += f" {nc:7d}   {x:8.0f} {np.mean(sims):8.0f} +-{np.std(sims):4.0f} {z:+6.2f}  " if sym is R else f"   {x:8.0f} {np.mean(sims):8.0f} +-{np.std(sims):4.0f} {z:+6.2f}"
    print(line, flush=True)
print(f"{len(zs)} values: mean {np.mean(zs):+.2f}, sd {np.std(zs):.2f}, largest {max(zs):+.2f}.  For scale: English under a key that depends only on the class gives z in the hundreds.")
