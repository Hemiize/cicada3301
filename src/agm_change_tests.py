"""Are odd-sum words 'periodic words with something done to them'?
A. One local change: take the real even-sum words, change ONE rune (random place) by a random odd amount
   (which flips the sum parity unless it wraps), measure the five-apart echo that survives.  Also two changes.
   Compare with the odd-sum words' echo (31/1051).
B. Transposition after encipherment: the number of equal rune pairs at ANY two places of a word is
   unchanged by permuting the word.  Compare odd-sum vs even-sum words of the same length (bootstrap over
   words).  If odd-sum words were transposed periodic words, they would carry the same excess.
   Reference: the same count for a shuffled baseline (runes dealt at random into words of the same lengths,
   keeping the no-doubles rule by rejection) to see the excess of even words.
C. Sub-word structure of odd-sum words: pairs at distance 5 split by whether they straddle the middle,
   and echo in odd words counted from the END (pairs whose places from the end are equal mod 5 are the same
   pairs, so instead: the prefix/suffix test): echo in the first 6 runes vs the last 6 runes."""
import sys, os; sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, lp, cumsum_key as CK
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L)
ws = np.add.reduceat(c, first); beta = ws % 2
words = [c[first[i]:first[i] + L[i]].copy() for i in range(nw)]
ev = [x for x, b in zip(words, beta) if b == 0]; od = [x for x, b in zip(words, beta) if b == 1]
rng = np.random.default_rng(5)
def echo(wl, d=5):
    e = n = 0
    for x in wl:
        if len(x) > d: e += int((x[d:] == x[:-d]).sum()); n += len(x) - d
    return e, n
print("A. local changes applied to the real even-sum words (200 runs each)")
for nch in (1, 2, 3):
    res = []; par = []
    for _ in range(200):
        out = []
        for x in ev:
            y = x.copy()
            for _k in range(nch):
                j = rng.integers(len(y)); y[j] = (y[j] + 2 * rng.integers(0, 14) + 1) % 29
            out.append(y);
        e, n = echo(out); res.append(e / n); par.append(np.mean([y.sum() % 2 for y in out]))
    print(f"   {nch} change(s): echo {100*np.mean(res):.2f} ± {100*np.std(res):.2f} %  (share now odd-sum {np.mean(par):.3f})")
e, n = echo(od); print(f"   real odd-sum words: {e}/{n} = {100*e/n:.2f} %;  even-sum {echo(ev)[0]}/{echo(ev)[1]}")
# and only long words (>=8): a single change spares more pairs
for nm, wl in (("even", ev), ("odd", od)):
    e, n = echo([x for x in wl if len(x) >= 8]); print(f"   words of length >= 8, {nm}: {e}/{n} = {100*e/n:.2f} %")

print("\nB. equal pairs at any two places (permutation invariant), by length")
def allpairs(x):
    v = np.bincount(x, minlength=29); return int((v * (v - 1) // 2).sum())
def tot(wl, lmin):
    s = [allpairs(x) for x in wl if len(x) >= lmin]; n = [len(x) * (len(x) - 1) // 2 for x in wl if len(x) >= lmin]
    return np.array(s), np.array(n)
def shuffled(wl):
    pool = np.concatenate(wl); out = []
    for x in wl:
        while True:
            y = rng.choice(pool, len(x))
            if len(y) < 2 or not (y[1:] == y[:-1]).any(): break
        out.append(y)
    return out
for lmin in (6, 8):
    se, ne = tot(ev, lmin); so, no = tot(od, lmin)
    sh = [tot(shuffled([x for x in ev + od if len(x) >= lmin]), lmin) for _ in range(30)]
    shr = np.mean([a.sum() / b.sum() for a, b in sh])
    be = [ (lambda ix: se[ix].sum() / ne[ix].sum())(rng.integers(0, len(se), len(se))) for _ in range(2000)]
    bo = [ (lambda ix: so[ix].sum() / no[ix].sum())(rng.integers(0, len(so), len(so))) for _ in range(2000)]
    print(f"   length >= {lmin}: even {se.sum()}/{ne.sum()} = {100*se.sum()/ne.sum():.2f} % (boot sd {100*np.std(be):.2f}); odd {so.sum()}/{no.sum()} = {100*so.sum()/no.sum():.2f} % (sd {100*np.std(bo):.2f}); shuffled, no doubles: {100*shr:.2f} %")
    print(f"      excess over shuffled: even {se.sum() - shr*ne.sum():+.1f}, odd {so.sum() - shr*no.sum():+.1f}; five-apart excess of even words alone {echo([x for x in ev if len(x)>=lmin])[0] - 0.0345*echo([x for x in ev if len(x)>=lmin])[1]:+.1f}")

print("\nC. odd-sum words: equal pairs per distance, excluding nothing, against shuffled-in-word null (runes of each word permuted, 500 runs)")
for nm, wl in (("even", ev), ("odd", od)):
    wl6 = [x for x in wl if len(x) >= 3]
    real = [echo(wl6, d)[0] for d in range(1, 8)]
    nul = []
    for _ in range(300):
        pw = []
        for x in wl6:
            for _t in range(50):
                y = rng.permutation(x)
                if not (y[1:] == y[:-1]).any(): break
            pw.append(y)
        nul.append([echo(pw, d)[0] for d in range(1, 8)])
    nul = np.array(nul)
    print(f"   {nm}: " + "  ".join(f"d{d+1}: {real[d]} ({nul[:,d].mean():.1f}±{nul[:,d].std():.1f})" for d in range(7)))
