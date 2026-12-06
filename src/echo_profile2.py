"""Follow-up to echo_profile.py: multiplicative alphabets in other number conventions, and
affine alphabets with one multiplier per word (two echo pairs of one word: the ratio of their
differences is the ratio of the plaintext differences)."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
import echo_profile as E
N = 29; rng = np.random.default_rng(2)
INV = E.INV; PR = np.array([int(x) for x in lp.PRIME]) % N
CONV = {"index": np.arange(N), "index + 1": (np.arange(N) + 1) % N, "prime mod 29": PR}
print("ratio of the two runes of a within-word pair, value 1 (the echo) left out; share of the English profile")
for name, v in CONV.items():
    for lag in (4, 5, 6):
        res = []
        for words in (E.CW, E.EW):
            a, b = E.pairs(words, lag); x, y = v[a], v[b]; m = (x != 0) & (y != 0)
            res.append(np.bincount((y[m] * INV[x[m]]) % N, minlength=N)[1:].astype(float))
        l, s = E.fit(res[0], res[1], np.arange(1, 28))
        print(f"  {name:13s} distance {lag}: {int(res[0].sum())} pairs, share {l:+.3f} +- {s:.3f} (z {l / s:+.1f})")
print("two echo pairs in one word (places j, j+5 and j+1, j+6): ratio of the two cipher differences, both non-zero")
def rat(words, lag):
    out = []
    for w in words:
        for j in range(len(w) - lag - 1):
            d0 = (int(w[j + lag]) - int(w[j])) % N; d1 = (int(w[j + lag + 1]) - int(w[j + 1])) % N
            if d0 and d1:
                out.append(d1 * int(INV[d0]) % N)
    return np.bincount(out, minlength=N)[1:].astype(float)
for lag in (4, 5, 6):
    o = rat(E.CW, lag); q = rat(E.EW, lag); l, s = E.fit(o, q, np.arange(28))
    chi = ((o - o.mean()) ** 2 / o.mean()).sum(); qq = q / q.sum()
    print(f"  distance {lag}: {int(o.sum())} pair-pairs, chi-square {chi:.1f} (27 df), share of the English profile {l:+.3f} +- {s:.3f} (z {l / s:+.1f}); English profile itself: largest x28 {qq.max() * 28:.2f}, smallest {qq.min() * 28:.2f}")
