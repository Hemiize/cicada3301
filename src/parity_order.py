"""If the parity of a word's rune-number sum marks two kinds of words, one kind may be filler.
Key-free test: English word order shows in the word lengths (neighbouring lengths correlate at
about -0.14; a clause ends on a long word and starts with a short one).  The unread text as a
whole shows none of it.  Here the same statistics on the even-sum words alone and on the odd-sum
words alone (the other kind removed, neighbours = next word of the same kind inside the clause).
Null: lengths shuffled among the words of that kind inside each clause, 4,000 shuffles.
Scale: Emerson + Mabinogion words with every second word (at random, share 0.5) replaced by a
filler word of a length drawn from the same histogram; statistics on the kept words."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK, agx_lib
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]; cl = Ly["cl"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; ws = np.add.reduceat(c, first); beta = ws % 2; wcl = cl[first]
rng = np.random.default_rng(1)


def stat(Lx, groups):
    a = np.concatenate([Lx[g[:-1]] for g in groups if len(g) > 1]); b = np.concatenate([Lx[g[1:]] for g in groups if len(g) > 1])
    r = np.corrcoef(a, b)[0, 1]; g3 = [g for g in groups if len(g) >= 3]
    return r, np.mean([Lx[g[-1]] for g in g3]), np.mean([Lx[g[0]] for g in g3])


def test(label, Lx, cls, sel, K=4000):
    groups = [np.flatnonzero((cls == k) & sel) for k in np.unique(cls)]; groups = [g for g in groups if len(g)]
    real = np.array(stat(Lx, groups)); sh = []
    for _ in range(K):
        Ly_ = Lx.copy()
        for g in groups: Ly_[g] = rng.permutation(Ly_[g])
        sh.append(stat(Ly_, groups))
    sh = np.array(sh); z = (real - sh.mean(0)) / sh.std(0)
    print(f"   {label:44s} words {int(sel.sum()):5d}: neighbour correlation {real[0]:+.3f} (z {z[0]:+.1f}); last word of a clause {real[1]:.2f} (z {z[1]:+.1f}); first word {real[2]:.2f} (z {z[2]:+.1f})")


print("UNREAD TEXT")
test("all words", L, wcl, np.ones(len(L), bool))
test("even-sum words only", L, wcl, beta == 0)
test("odd-sum words only", L, wcl, beta == 1)
test("words ending on an odd-index rune", L, wcl, c[first + L - 1] % 2 == 1)
test("words ending on an even-index rune", L, wcl, c[first + L - 1] % 2 == 0)
test("words starting on an odd-index rune", L, wcl, c[first] % 2 == 1)
test("words starting on an even-index rune", L, wcl, c[first] % 2 == 0)
print("SCALE: English with half of the words replaced by filler of English lengths (clauses of 17 words)")
toks = agx_lib.english_tokens(); lens = np.array([len(t) for t in toks[:60000]])
for rep in range(3):
    s0 = int(rng.integers(0, 50000)); real_l = lens[s0:s0 + 1450]; m = 2896
    kind = rng.random(m) < 0.5; kind[np.flatnonzero(kind)[1450:]] = False; Lx = rng.choice(lens, m); Lx[np.flatnonzero(kind)] = real_l[:int(kind.sum())]
    cls = np.arange(m) // 17
    test("  planted: all words", Lx, cls, np.ones(m, bool), K=1000); test("  planted: message words only", Lx, cls, kind, K=1000); test("  planted: filler words only", Lx, cls, ~kind, K=1000)
