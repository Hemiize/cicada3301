"""Key taken from the cipher runes just before the word (held fixed while the word is written).
Rune at place j of a word, context = cipher rune m places before the word start (m = 1..20),
for each place class j mod 5 and for each exact place j = 0..7.  Any tableau: chi-square of the
table (context rune x rune) against shuffled contexts.  Also context = rune m places before
the START OF THE CLAUSE and before the start of the line."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
from words2 import word_spans2
N = 29
rng = np.random.default_rng(3)
rows = []   # (rune, place, [context runes m = 1..20] or -1)
M = 20
for k in range(7, 16):
    c = np.array(lp.idx(S[k]))
    for a, b in word_spans2(S[k]):
        ctx = [c[a - m] if a - m >= 0 else -1 for m in range(1, M + 1)]
        for i in range(a, b):
            rows.append([c[i], i - a] + ctx)
R = np.array(rows)
def z(x, y):
    ok = x >= 0; x = x[ok]; y = y[ok]; n = len(x)
    if n < 300: return None
    t = np.bincount(x * N + y, minlength=N * N).reshape(N, N).astype(float)
    e = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / n
    with np.errstate(divide="ignore", invalid="ignore"):
        chi = np.where(e > 0, (t - e) ** 2 / e, 0).sum()
    df = ((t.sum(1) > 0).sum() - 1) * ((t.sum(0) > 0).sum() - 1)
    return (chi - df) / np.sqrt(2 * df), n
res = []
for m in range(1, M + 1):
    for j in range(5):
        sel = R[:, 1] % 5 == j
        v = z(R[sel, 1 + m], R[sel, 0])
        if v: res.append((v[0], f"rune {m} before the word, place class {j}", v[1]))
    for j in range(8):
        sel = R[:, 1] == j
        v = z(R[sel, 1 + m], R[sel, 0])
        if v: res.append((v[0], f"rune {m} before the word, place {j}", v[1]))
# structured: key for place class j is the rune (5 - j) before the word, or (j + 1) before
for name, f in (("rune 5-j before the word", lambda j: 5 - j), ("rune j+1 before the word", lambda j: j + 1),
                ("rune 10-j before", lambda j: 10 - j), ("rune j+6 before", lambda j: j + 6)):
    x = np.array([r[1 + f(r[1] % 5)] for r in R]); v = z(x, R[:, 0]); res.append((v[0], name + " (all places)", v[1]))
zs = np.array([r[0] for r in res])
print(f"{len(res)} contexts: mean z {zs.mean():+.2f}, sd {zs.std():.2f}")
for r in sorted(res, reverse=True)[:10]:
    print(f"  z {r[0]:+.2f}  {r[1]}  ({r[2]} runes)")
print("  (rune 1 before the word at place 0 is the missing doubles)")
