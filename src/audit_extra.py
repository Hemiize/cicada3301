"""Independent audit, part 2: English in-word lag profile, look-elsewhere for D, cross-break lag 5,
tails, C by length, lag-5 difference profile in even-sum words, word-aligned repeat odds.
Output: audit_extra.txt"""
import sys, math
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, "C:/Claude/cicada3301/src")
import lp, cumsum_key as CK, agx_lib
from scipy import stats as st

N = 29
rng = np.random.default_rng(7)
Ly = CK.layout(); c = Ly["c"].astype(int); n = len(c); w = Ly["w"]; sec = Ly["sec"]
wi = w - w[0]; L = np.bincount(wi); nw = len(L); first = np.r_[0, np.cumsum(L)[:-1]]
ws = np.add.reduceat(c, first); beta = ws % 2; pos = np.arange(n) - first[wi]
out = []
def pr(*a):
    s = " ".join(str(x) for x in a); print(s); out.append(s)
def shuf_in_word(x):
    o = np.lexsort((rng.random(n), wi)); return x[o]

# English
toks = agx_lib.english_tokens()
e = np.concatenate(toks); el = np.array([len(t) for t in toks]); ef = np.r_[0, np.cumsum(el)[:-1]]
ewi = np.repeat(np.arange(len(toks)), el); epos = np.arange(len(e)) - ef[ewi]
pr(f"English reference: {len(toks)} words, {len(e)} runes")
line = "English in-word equality rate by lag:"
for g in range(1, 9):
    i = np.flatnonzero(epos >= g); line += f"  L{g}: {(e[i]==e[i-g]).mean()*100:.2f}%"
pr(line)
pr(f"English adjacent doubles over the joined text: {(e[1:]==e[:-1]).mean()*100:.2f}%;  flat 1/29 = {100/29:.2f}%")
for cv, nm in ((0, "even-sum"), (1, "odd-sum")):
    line = f"Liber Primus {nm} words:"
    for g in range(1, 9):
        i = np.flatnonzero(pos >= g); m = beta[wi[i]] == cv; line += f"  L{g}: {(c[i]==c[i-g])[m].mean()*100:.2f}%"
    pr(line)

# lag-5 difference profile in even-sum words vs English lag-5 difference profile
i = np.flatnonzero(pos >= 5)
d_e = (e[np.flatnonzero(epos >= 5)] - e[np.flatnonzero(epos >= 5) - 5]) % N
pe = np.bincount(d_e, minlength=N) / len(d_e)
for cv, nm in ((0, "even-sum"), (1, "odd-sum")):
    m = beta[wi[i]] == cv; d = (c[i] - c[i-5])[m] % N; h = np.bincount(d, minlength=N)
    nz = h[1:]; exp_eng = pe[1:] / pe[1:].sum() * nz.sum()
    # correlation of the non-zero difference histogram with the English one (additive key reuse predicts positive)
    r = np.corrcoef(nz, pe[1:])[0, 1]
    chi_flat = ((nz - nz.mean())**2 / nz.mean()).sum()
    pr(f"lag-5 differences in {nm} words: zero {h[0]}/{h.sum()}; non-zero chi2 vs flat {chi_flat:.1f} (df 27); corr with English non-zero profile {r:+.3f}")
# same for d = c - c' reversed sign (c = k - p) is the same profile mirrored; report mirrored too
pr(f"English lag-5 difference profile: zero {pe[0]*100:.2f}%, max non-zero {pe[1:].max()*100:.2f}%, min {pe[1:].min()*100:.2f}%")

# lag 5 across word breaks
j = np.arange(5, n); cross = wi[j] != wi[j-5]
pr(f"lag-5 equality across word breaks: {(c[j]==c[j-5])[cross].sum()} / {cross.sum()} ({(c[j]==c[j-5])[cross].mean()*100:.2f}%), inside words {(c[j]==c[j-5])[~cross].sum()} / {(~cross).sum()}")
for cv, nm in ((0, "even"), (1, "odd")):
    m = cross & (beta[wi[j]] == cv) & (beta[wi[j-5]] == cv)
    pr(f"   across breaks, both words {nm}-sum: {(c[j]==c[j-5])[m].sum()} / {m.sum()} ({(c[j]==c[j-5])[m].mean()*100:.2f}%)")

# C by word length
pr("C by word length (lag-5 hits / pairs):")
for l in range(6, 15):
    row = []
    for cv in (0, 1):
        q = np.flatnonzero((L == l) & (beta == cv)); hh = sum((c[first[x]+5:first[x]+l] == c[first[x]:first[x]+l-5]).sum() for x in q)
        row.append(f"{hh}/{len(q)*(l-5)}")
    pr(f"   length {l:2d}: even-sum {row[0]:>8s}   odd-sum {row[1]:>8s}")

# tails
pr("binomial tails at p = 1/29 (one-sided):")
for nm, h, t in (("A doubles", 86, 12955), ("B lag5", 104, 2105), ("C even", 73, 1054), ("C odd", 31, 1051), ("D", 80, 1290)):
    lo = st.binom.cdf(h, t, 1/29); hi = st.binom.sf(h-1, t, 1/29)
    pr(f"   {nm:10s} {h}/{t}: P(<=) {lo:.2e}  P(>=) {hi:.2e}")
pr(f"   F: Poisson(18.4) P(X<=2) = {st.poisson.cdf(2, 18.4):.2e}")
pr(f"   C contrast even vs odd: Fisher exact two-sided p = {st.fisher_exact([[73, 1054-73], [31, 1051-31]])[1]:.2e}")

# D look-elsewhere: max over affine maps y = a x + b (a 1..28, b 0..28, minus identity) and lags 1..8, under in-word shuffle
def table(x, g):
    k = np.flatnonzero(pos >= g); T = np.zeros((N, N)); np.add.at(T, (x[k-g], x[k]), 1); return T
A_ = np.arange(1, N); B_ = np.arange(N); X_ = np.arange(N)
def best(x):
    bz = -9; arg = None
    for g in range(1, 9):
        T = table(x, g); tot = T.sum(); ex = tot / N; sd = math.sqrt(ex * (1 - 1/N))
        for a in A_:
            Y = (a * X_[None, :] + B_[:, None]) % N        # b x
            cnt = T[X_[None, :], Y].sum(1)
            for b in B_:
                if a == 1 and b == 0: continue
                z = (cnt[b] - ex) / sd
                if z > bz: bz, arg = z, (g, a, b, int(cnt[b]), int(tot))
    return bz, arg
bz, arg = best(c)
pr(f"D look-elsewhere: real best z {bz:.2f} at lag {arg[0]}, y = {arg[1]} x + {arg[2]} ({arg[3]}/{arg[4]})  [c[i] + 2 c[i-6] = 24 is y = 27 x + 24]")
nul = []; nul2 = []
for t in range(200):
    x = shuf_in_word(c); nul.append(best(x)[0])
    y = rng.integers(0, N, n); nul2.append(best(y)[0])
nul = np.array(nul); nul2 = np.array(nul2)
pr(f"   in-word shuffled text: best z mean {nul.mean():.2f}, 95% {np.quantile(nul,.95):.2f}, max {nul.max():.2f}, share >= real {(nul>=bz).mean():.3f}")
pr(f"   iid flat text:         best z mean {nul2.mean():.2f}, 95% {np.quantile(nul2,.95):.2f}, max {nul2.max():.2f}, share >= real {(nul2>=bz).mean():.3f}")

# G: word-aligned two-word repeats
pairs = {}
for q in range(nw - 1):
    pairs.setdefault((tuple(c[first[q]:first[q]+L[q]]), tuple(c[first[q+1]:first[q+1]+L[q+1]])), []).append(q)
rep = [(k, v) for k, v in pairs.items() if len(v) > 1]
pr(f"G: repeated consecutive word pairs (exact): {len(rep)}: " + "; ".join(" ".join('-'.join(lp.LAT[x] for x in ww) for ww in k) + f" at words {v}" for k, v in rep))
# expected number of repeated word-pairs if runes were flat iid, given the word lengths
exp = 0.0
from collections import Counter
cnt = Counter((L[q], L[q+1]) for q in range(nw - 1))
for (a, b), m in cnt.items(): exp += m * (m - 1) / 2 / N ** (a + b)
pr(f"   expected under flat iid runes with the real word lengths: {exp:.4f}  (dominated by short pairs)")
cnt1 = Counter(L)
reps1 = Counter(tuple(c[first[q]:first[q]+L[q]]) for q in range(nw))
for l in range(1, 6):
    ws_ = [k for k in reps1 if len(k) == l]; m = cnt1[l]
    pr(f"   single words of length {l}: {m} words, {len(ws_)} distinct, repeated-pair count {sum(v*(v-1)//2 for k,v in reps1.items() if len(k)==l)}, flat expectation {m*(m-1)/2/N**l:.2f}")
open("C:/Claude/cicada3301/audit_extra.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
