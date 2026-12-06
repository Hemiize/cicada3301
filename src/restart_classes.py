"""Key that restarts at every line / clause / page / section, indexed by word.
If runes with the same (word number in the unit, place in the word) share an alphabet in every
unit, that class of runes has the index of coincidence of English.  Chi-square of rune counts
per class against the overall counts, summed over classes with at least 20 runes, compared
with the same classes after shuffling the runes.  Counted from the start and from the end of
the unit; index by word+place class (mod 5), word+exact place, and rune number in the unit."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
N = 29
rng = np.random.default_rng(4)
rows = []
gl = gc = gp = 0
for k in range(7, 16):
    text = S[k]; word = 0; place = 0; inword = False; line = clause = page = 0
    for ch in text:
        if ch in lp.RUNE_IDX:
            if not inword: inword = True; place = 0
            rows.append([lp.RUNE_IDX[ch], k, gp + page, gl + line, gc + clause, word, place]); place += 1
        elif ch == chr(10): line += 1
        elif ch == "%": page += 1
        elif ch == "/": continue
        else:
            if inword: word += 1; inword = False
            if ch == ".": clause += 1
    if inword: word += 1
    gl += line + 1; gc += clause + 1; gp += page + 1
R = np.array(rows); c = R[:, 0]; n = len(R)
def per_unit(unit):
    """word number and rune number inside the unit, from the start and from the end"""
    u = R[:, unit]; w = R[:, 5] + 100000 * R[:, 1]
    wi = np.zeros(n, int); ri = np.zeros(n, int); wie = np.zeros(n, int); rie = np.zeros(n, int)
    start = 0
    for i in range(1, n + 1):
        if i == n or u[i] != u[start]:
            ws = w[start:i]; _, inv = np.unique(ws, return_inverse=True)
            # keep order of appearance
            first = {}; 
            for x in ws: first.setdefault(x, len(first))
            num = np.array([first[x] for x in ws])
            wi[start:i] = num; wie[start:i] = num.max() - num
            ri[start:i] = np.arange(i - start); rie[start:i] = np.arange(i - start)[::-1]
            start = i
    return wi, ri, wie, rie
def stat(cls, cc):
    _, inv = np.unique(cls, return_inverse=True)
    K = inv.max() + 1
    t = np.bincount(inv * N + cc, minlength=K * N).reshape(K, N).astype(float)
    r = t.sum(1); ok = r >= 20
    e = r[ok, None] * np.bincount(cc, minlength=N)[None, :] / len(cc)
    return (((t[ok] - e) ** 2) / e).sum(), int(ok.sum()), int(r[ok].sum())
def test(name, cls):
    real, K, m = stat(cls, c)
    sh = np.array([stat(cls, rng.permutation(c))[0] for _ in range(40)])
    return ((real - sh.mean()) / sh.std(), name, K, m)
res = []
place = R[:, 6]
for uname, unit in (("line", 3), ("clause", 4), ("page", 2), ("section", 1)):
    wi, ri, wie, rie = per_unit(unit)
    pe = np.zeros(n, int)   # place from the word end
    # place from end needs the word length
    key = R[:, 1] * 100000 + R[:, 5]
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    pe = cnt[inv] - 1 - place
    res.append(test(f"{uname}: word number, place class", wi * 5 + place % 5))
    res.append(test(f"{uname}: word number, exact place", wi * 40 + np.minimum(place, 39)))
    res.append(test(f"{uname}: word number from the end, place class", wie * 5 + place % 5))
    res.append(test(f"{uname}: word number from the end, place from the word end", wie * 40 + np.minimum(pe, 39)))
    res.append(test(f"{uname}: word number, place from the word end", wi * 40 + np.minimum(pe, 39)))
    res.append(test(f"{uname}: rune number", ri))
    res.append(test(f"{uname}: rune number from the end", rie))
    res.append(test(f"{uname}: 5 * word number + place class, mod 29", (wi * 5 + place % 5) % 29))
# control: clause restart, key by (word number, place class), English, 10 % nulls
from fingerprint import prose_corpus
eng = np.array(prose_corpus("runes", "train")[:n]); nulls = rng.random(n) < 0.10
wi, ri, wie, rie = per_unit(4)
cls = wi * 5 + place % 5
perm = {x: rng.permutation(N) for x in np.unique(cls)}
saved = c.copy()
c = np.where(nulls, rng.integers(0, N, n), np.array([perm[x][p] for x, p in zip(cls, eng)]))
ctrl = test("control (clause restart, word number + place class)", cls)
c = saved
print(f"control z {ctrl[0]:.1f} ({ctrl[2]} classes, {ctrl[3]} runes)")
for z, name, K, m in sorted(res, reverse=True):
    print(f"  z {z:+6.2f}  {name}  ({K} classes, {m} runes)")
