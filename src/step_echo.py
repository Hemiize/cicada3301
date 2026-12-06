"""Step echo.  In a chain cipher (rune = previous rune + step, step from plaintext and key) a
key that repeats every g places inside a word gives EQUAL STEPS g apart when the plaintext
runes are equal:  c_i - c_(i-1) = c_(i+g) - c_(i+g-1).  Counted for g = 2..12,
(a) all four runes in one word, (b) the first step may come in from the previous word,
(c) all other placements.  Also with the rune pairs that are plain repeats left out
(c_i = c_(i+g) and c_(i-1) = c_(i+g-1)), and for steps taken mod 28 conventions that differ
only by a constant (irrelevant).  Null: runes shuffled within the section, keeping words."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
from words2 import word_spans2
N = 29
rng = np.random.default_rng(12)
secs = []
for k in range(7, 16):
    c = np.array(lp.idx(S[k])); wid = np.zeros(len(c), int); pl = np.zeros(len(c), int)
    for n, (a, b) in enumerate(word_spans2(S[k])):
        wid[a:b] = n; pl[a:b] = np.arange(b - a)
    secs.append((c, wid, pl))
def count(c, wid, pl, g):
    s = (c[1:] - c[:-1]) % N                      # s[i] = step into rune i+1
    eq = s[:-g] == s[g:]                          # step into rune i+1 equals step into rune i+1+g
    r1 = wid[1:][:-g]; r2 = wid[1:][g:]           # words of the two target runes
    p1 = pl[1:][:-g]                              # place of the first target rune
    same = r1 == r2
    inner = same & (p1 >= 1)                      # the first step starts inside the same word
    edge = same & (p1 == 0)                       # the first step comes from the previous word
    rep = (c[1:][:-g] == c[1:][g:])               # plain rune repeat (then equal steps mean a repeated pair)
    out = []
    for sel in (inner, edge, ~same):
        out += [int((eq & sel).sum()), int(sel.sum()), int((eq & sel & ~rep).sum()), int((sel & ~rep).sum())]
    return out
def gen(n):
    x = np.empty(n, dtype=np.int64); x[0] = rng.integers(0, N)
    r = rng.integers(0, N, n); u = rng.random(n); alt = rng.integers(1, N, n)
    for i in range(1, n):
        v = r[i]
        if v == x[i - 1] and u[i] < 0.81: v = (v + alt[i]) % N
        x[i] = v
    return x
print("equal steps g apart: found / slots = rate %, z against random doubles-suppressed text (200 runs)")
print("  g   both steps inside one word          first step enters the word          other placements        | inside one word, plain rune repeats left out")
for g in range(2, 13):
    tot = np.zeros(12, int)
    for c, wid, pl in secs: tot += np.array(count(c, wid, pl, g))
    sim = np.zeros((200, 12))
    for t in range(200):
        for c, wid, pl in secs: sim[t] += np.array(count(gen(len(c)), wid, pl, g))
    def cell(a):
        m, n = tot[a], tot[a + 1]; mu, sd = sim[:, a].mean(), sim[:, a].std()
        return f"{m:4d} / {n:5d} = {100 * m / max(n, 1):5.2f} %  z {(m - mu) / max(sd, 1e-9):+5.2f}"
    print(f" {g:2d}   {cell(0)}     {cell(4)}     {cell(8)}   | {cell(2)}")
