"""Word-length order by parity class.  English has a negative lag-1 correlation of word lengths (about -0.15)
and a strong (length, next length) table.  The full unsolved text has none.  If the even-sum words alone
were the message in order (odd-sum words inserted), the even-only subsequence would carry the English
dependence; if both classes are separate interleaved messages, both subsequences would.
Statistic: lag-1 correlation r and chi-square z of the (length, next length) table (lengths capped at 8)
against shuffles of the same subsequence; also within sentences only.
Controls: Emerson (plain spelling) words, (a) in order, (b) with random-length null words inserted at
random 50 % of slots (the real words' subsequence should keep the dependence), (c) two Emerson streams
interleaved at random."""
import sys, os; sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, lp, cumsum_key as CK
from words2 import text_words, plain_spell
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]; cl = Ly["cl"]; sec = Ly["sec"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L)
ws = np.add.reduceat(c, first); beta = ws % 2
rng = np.random.default_rng(17)
def chi(x):
    t = np.zeros((9, 9)); np.add.at(t, (x[:-1], x[1:]), 1)
    e = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / t.sum(); m = e > 0
    return ((t - e) ** 2 / np.where(m, e, 1))[m].sum()
def st(Ls, nsh=300):
    Lc = np.minimum(Ls, 8); r = np.corrcoef(Ls[:-1], Ls[1:])[0, 1]; c0 = chi(Lc)
    sh = np.array([chi(rng.permutation(Lc)) for _ in range(nsh)])
    rs = np.array([np.corrcoef(*(lambda p: (p[:-1], p[1:]))(rng.permutation(Ls)))[0, 1] for _ in range(nsh)])
    return f"n {len(Ls):5d}  r {r:+.3f} (shuffled sd {rs.std():.3f}, z {(r - rs.mean())/rs.std():+.2f})  chi2 z {(c0 - sh.mean())/sh.std():+.2f}"
print("real text")
print("   all words          " + st(L))
print("   even-sum words only " + st(L[beta == 0]))
print("   odd-sum words only  " + st(L[beta == 1]))
for b in (0, 1):
    # within-sentence consecutive same-class pairs only: concatenate per sentence with a breaker removed
    pass
ew = [len(plain_spell(x)) for x in text_words("data/texts/emerson_essays1.txt")]
ew = np.array([x for x in ew if x > 0])
print("controls (Emerson, plain spelling)")
E = ew[10000:10000 + 2896]; print("   in order           " + st(E))
# (b) nulls inserted: real stream with ~ 1448 real words, nulls with lengths drawn from English, random slots
real = ew[20000:20000 + 1448]; nul = rng.choice(ew, 1448); mask = rng.permutation(np.r_[np.zeros(1448, int), np.ones(1448, int)])
mix = np.empty(2896, int); mix[mask == 0] = real; mix[mask == 1] = nul
print("   nulls at 50 % of slots: all " + st(mix)); print("      real-word subsequence " + st(mix[mask == 0])); print("      null subsequence      " + st(mix[mask == 1]))
# (c) two English streams interleaved at random
A = ew[30000:30000 + 1448]; B = ew[40000:40000 + 1448]
mix2 = np.empty(2896, int); mix2[mask == 0] = A; mix2[mask == 1] = B
print("   two streams interleaved: all " + st(mix2)); print("      stream A " + st(mix2[mask == 0]))
