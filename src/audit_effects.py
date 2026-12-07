"""Independent audit: recompute effects A-G from the raw runes, split them (sections 7-11 vs 12-15,
odd- vs even-numbered words) with fitting nulls, test alternative class definitions (H) and
carrier words (I).  Output: audit_effects.txt"""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, "C:/Claude/cicada3301/src")
import lp, cumsum_key as CK

N = 29
rng = np.random.default_rng(20261207)
Ly = CK.layout(); c = Ly["c"].astype(int); n = len(c)
w = Ly["w"]; sec = Ly["sec"]
wi = w - w[0]; L = np.bincount(wi); nw = len(L); first = np.r_[0, np.cumsum(L)[:-1]]
ws = np.add.reduceat(c, first); beta = ws % 2; pos = np.arange(n) - first[wi]
wsec = sec[first]
P = np.array(lp.PRIME)
R = 2000
out = []
def pr(*a):
    s = " ".join(str(x) for x in a); print(s); out.append(s)

def shuf_in_word(x):
    o = np.lexsort((rng.random(n), wi)); return x[o]

groups_len = [np.flatnonzero(L == l) for l in np.unique(L)]
def perm_words(x, key=None):
    """permute words among slots of the same length (and same key class if key is given)"""
    src = np.arange(nw)
    if key is None:
        gs = groups_len
    else:
        gs = [np.flatnonzero((L == l) & (key == k)) for l in np.unique(L) for k in np.unique(key)]
    for g in gs:
        if len(g) > 1: src[g] = g[rng.permutation(len(g))]
    idx = first[src[wi]] + pos
    return x[idx]

def ztab(real, nul):
    nul = np.asarray(nul, float); mu = nul.mean(0); sd = nul.std(0) + 1e-12
    return mu, sd, (real - mu) / sd, (nul <= real).mean(0), (nul >= real).mean(0)

# split masks over runes (by the word the rune belongs to)
S1 = wsec <= 11; S2 = ~S1
ODDW = (np.arange(nw) % 2) == 1
splits = {"all": np.ones(nw, bool), "sec 7-11": S1, "sec 12-15": S2, "odd-numbered words": ODDW, "even-numbered words": ~ODDW}

# ---------------- A: doubles --------------------------------------------------------------
pr("== A. neighbouring equal runes ==")
d = c[1:] == c[:-1]
inw = wi[1:] == wi[:-1]
pr(f"all adjacent pairs: {d.sum()} / {n-1}; flat chance {(n-1)/N:.1f}; frequency-based chance {(n-1)*((np.bincount(c,minlength=N)/n)**2).sum():.1f}")
pr(f"   inside a word: {d[inw].sum()} / {inw.sum()} (chance {inw.sum()/N:.1f});  across a word break: {d[~inw].sum()} / {(~inw).sum()} (chance {(~inw).sum()/N:.1f})")
# split; inside-word part with in-word shuffle null; across-break part with word permutation null
def A_stats(x):
    d = x[1:] == x[:-1]; ow = wi[:-1]
    r = []
    for nm, m in splits.items():
        mm = m[ow]
        r += [(d & inw & mm).sum(), (d & ~inw & mm).sum()]
    return np.array(r)
realA = A_stats(c)
nulA_in = np.array([A_stats(shuf_in_word(c)) for _ in range(R)])
nulA_wp = np.array([A_stats(perm_words(c)) for _ in range(R)])
for k, nm in enumerate(splits):
    a, b = realA[2*k], realA[2*k+1]
    mi, si = nulA_in[:, 2*k].mean(), nulA_in[:, 2*k].std()
    mb, sb = nulA_wp[:, 2*k+1].mean(), nulA_wp[:, 2*k+1].std()
    pr(f"   {nm:20s} inside words {a:4d} vs in-word shuffle {mi:6.1f}+-{si:4.1f} (z {(a-mi)/si:+.1f});  across breaks {b:4d} vs word permutation {mb:6.1f}+-{sb:4.1f} (z {(b-mb)/sb:+.1f})")
# sections individually
line = "   by section (all adjacent pairs incl. breaks, / pairs, ratio to 1/29): "
for s in range(7, 16):
    m = (sec[1:] == s) & (sec[:-1] == s)
    line += f" {s}: {d[m].sum()}/{m.sum()} ({d[m].sum()/(m.sum()/N):.2f})"
pr(line)

# ---------------- B, C, D: in-word lag laws ----------------------------------------------
pr("\n== B, C, D. in-word laws (null: runes shuffled inside each word, preserves word sum and length) ==")
def lagmask(g): return pos >= g
def lag_hits(x, g, fn):
    m = lagmask(g); i = np.flatnonzero(m)
    return i, fn(x[i], x[i - g])
eqf = lambda a, b: a == b
Df = lambda a, b: (a + 2 * b) % N == 24
def BCD_stats(x, cls):
    r = []
    for g, fn in ((5, eqf), (6, Df)):
        i, h = lag_hits(x, g, fn); ow = wi[i]
        for nm, m in splits.items():
            for cv in (0, 1, None):
                mm = m[ow] if cv is None else m[ow] & (cls[ow] == cv)
                r += [h[mm].sum(), mm.sum()]
    return np.array(r)
labels = []
for g in ("B lag5 equal", "D lag6 c+2c'=24"):
    for nm in splits:
        for cv in ("even-sum", "odd-sum", "any"):
            labels.append((g, nm, cv))
realB = BCD_stats(c, beta)
nulB = np.array([BCD_stats(shuf_in_word(c), beta) for _ in range(R)])
for k, (g, nm, cv) in enumerate(labels):
    h, t = realB[2*k], realB[2*k+1]; v = nulB[:, 2*k]
    pr(f"   {g:16s} {nm:20s} {cv:9s} {h:4d} / {t:5d}  shuffle {v.mean():6.1f}+-{v.std():4.1f}  z {(h-v.mean())/v.std():+5.2f}  P(>=) {(v>=h).mean():.4f}  flat {t/N:.1f}")

# lag profile, even vs odd words, lags 1..10 (equality)
pr("\n   lag profile of in-word equality (hits/pairs; shuffle mean) by word class:")
for cv in (0, 1):
    line = f"   {'even' if cv==0 else 'odd '}-sum:"
    for g in range(1, 11):
        i = np.flatnonzero(pos >= g); m = beta[wi[i]] == cv; h = (c[i] == c[i-g])[m].sum()
        line += f"  L{g}:{h}/{m.sum()}"
    pr(line)
# shuffle reference for lag profile
for cv in (0, 1):
    acc = np.zeros(10)
    for _ in range(300):
        x = shuf_in_word(c)
        for g in range(1, 11):
            i = np.flatnonzero(pos >= g); m = beta[wi[i]] == cv; acc[g-1] += (x[i] == x[i-g])[m].sum()
    pr(f"   {'even' if cv==0 else 'odd '}-sum shuffle means: " + "  ".join(f"L{g}:{acc[g-1]/300:.1f}" for g in range(1, 11)))

# ---------------- E: even-even sharing ----------------------------------------------------
pr("\n== E. nearby even-sum words share runes at the same place (pairs up to 6 even-sum words apart; null: even-sum words permuted among even-sum slots of the same length) ==")
M = 8; PAD = -1
X = np.full((nw, M), PAD)
for q in range(nw): X[q, :min(L[q], M)] = c[first[q]:first[q] + min(L[q], M)]
def E_stats(Xp, cls_idx, sub_masks, K=6):
    """cls_idx: word numbers of the class in text order.  returns per sub mask: agreements at places 0..7"""
    Y = Xp[cls_idx]; r = []
    for sm in sub_masks:
        s = sm[cls_idx]; acc = np.zeros(M); tot = np.zeros(M)
        for k in range(1, K + 1):
            a, b = Y[:-k], Y[k:]; o = (a != PAD) & (b != PAD)
            pm = (s[:-k] & s[k:])[:, None]
            acc += ((a == b) & o & pm).sum(0); tot += (o & pm).sum(0)
        r.append(np.r_[acc, tot])
    return np.array(r)
def class_perm(Xp, cls_idx):
    Xn = Xp.copy(); Ls = L[cls_idx]
    for l in np.unique(Ls):
        g = cls_idx[Ls == l]; Xn[g] = Xp[g[rng.permutation(len(g))]]
    return Xn
Esplits = {"all": splits["all"], "sec 7-11": S1, "sec 12-15": S2, "odd-numbered words": ODDW, "even-numbered words": ~ODDW}
def run_E(cls, label, RR=1000):
    idx = np.flatnonzero(cls)
    real = E_stats(X, idx, list(Esplits.values()))
    nul = np.array([E_stats(class_perm(X, idx), idx, list(Esplits.values())) for _ in range(RR)])
    pr(f"  {label}")
    res = {}
    for k, nm in enumerate(Esplits):
        h = real[k, :M]; t = real[k, M:]; v = nul[:, k, :M]
        h02 = h[:3].sum(); v02 = v[:, :3].sum(1)
        res[nm] = (h02, v02.mean(), (h02 - v02.mean()) / v02.std(), (v02 >= h02).mean())
        pr(f"   {nm:20s} places 0-2: {int(h02):4d} vs {v02.mean():6.1f}+-{v02.std():4.1f} z {(h02-v02.mean())/v02.std():+5.2f} P {(v02>=h02).mean():.4f} | per place z: " +
           " ".join(f"{(h[p]-v[:,p].mean())/max(v[:,p].std(),1e-9):+.1f}" for p in range(M)) + f" | pairs place0 {int(t[0])}")
    return res
run_E(beta == 0, "even-sum words (index sum)")
run_E(beta == 1, "odd-sum words (index sum), same statistic")

# ---------------- F: odd-odd first rune avoidance -----------------------------------------
pr("\n== F. odd-sum words of equal length up to 5 text words apart, same first rune (null: words permuted among slots of the same class and length) ==")
def F_stats(Xp, cls, sub_masks, K=5, col=0, which=1):
    r = []
    for sm in sub_masks:
        h = t = 0
        for dd in range(1, K + 1):
            a = np.arange(nw - dd); b = a + dd
            m = (L[a] == L[b]) & (cls[a] == which) & (cls[b] == which) & sm[a] & sm[b]
            h += (Xp[a, col] == Xp[b, col])[m].sum(); t += m.sum()
        r += [h, t]
    return np.array(r)
def perm_cls(Xp, cls):
    p = np.arange(nw)
    for l in np.unique(L):
        for k in (0, 1):
            g = np.flatnonzero((L == l) & (cls == k))
            if len(g) > 1: p[g] = g[rng.permutation(len(g))]
    return Xp[p]
def run_F(cls, label, which=1, RR=2000, quiet=False):
    sms = list(Esplits.values())
    real = F_stats(X, cls, sms, which=which)
    nul = np.array([F_stats(perm_cls(X, cls), cls, sms, which=which) for _ in range(RR)])
    res = {}
    for k, nm in enumerate(Esplits):
        h, t = real[2*k], real[2*k+1]; v = nul[:, 2*k]
        res[nm] = (h, t, v.mean(), (v <= h).mean())
        if not quiet:
            pr(f"   {label:28s} {nm:20s} {h:3d} / {t:4d}  null {v.mean():5.1f}+-{v.std():4.1f}  P(<=) {(v<=h).mean():.4f}")
    return res
run_F(beta, "odd-odd, index sum")
run_F(beta, "even-even, index sum", which=0)

# ---------------- G: repeated 6-run -------------------------------------------------------
pr("\n== G. repeated runs ==")
for g in (4, 5, 6, 7):
    keys = {}
    for i in range(n - g + 1):
        keys.setdefault(tuple(c[i:i+g]), []).append(i)
    rep = {k: v for k, v in keys.items() if len(v) > 1}
    npairs = sum(len(v)*(len(v)-1)//2 for v in rep.values())
    exp = (n - g + 1) * (n - g) / 2 / N**g
    pr(f"   {g}-grams: repeated pairs {npairs}, expected under flat iid {exp:.2f}" + (f"; {[( '-'.join(lp.LAT[x] for x in k), v) for k, v in rep.items()]}" if g >= 6 else ""))
# expected repeated 6-grams given the doubles deficit (Markov-1 surrogate with no doubles constraint): simulate
cnt = []
for _ in range(200):
    x = rng.integers(0, N, n)
    # impose doubles rate 86/12955 by resampling doubles
    while True:
        dd = np.flatnonzero(x[1:] == x[:-1]) + 1
        if len(dd) <= 86: break
        x[dd[:len(dd)-86]] = rng.integers(0, N, len(dd)-86)
    s = set(); r = 0
    for i in range(n - 5):
        t = tuple(x[i:i+6]); r += t in s; s.add(t)
    cnt.append(r)
cnt = np.array(cnt)
pr(f"   random flat text with 86 doubles: repeated 6-grams mean {cnt.mean():.3f}, P(>=1) {(cnt>=1).mean():.3f}")
i1, i2 = 6555, 12950
pr(f"   occurrence words: " + " | ".join(f"offset {i}: word {wi[i]} pos {pos[i]} len {L[wi[i]]}, next word len {L[wi[i]+1] if wi[i]+1<nw else '-'}, section {sec[i]}" for i in (i1, i2)))
pr(f"   context 1: " + " ".join(lp.LAT[v] + ('|' if k+1 < n and wi[k+1] != wi[k] else '') for k, v in zip(range(i1-12, i1+18), c[i1-12:i1+18])))
pr(f"   context 2: " + " ".join(lp.LAT[v] + ('|' if k+1 < n and wi[k+1] != wi[k] else '') for k, v in zip(range(i2-12, n), c[i2-12:n])))

# ---------------- H: alternative class definitions ---------------------------------------
pr("\n== H. class definitions: index sum vs 1-based sum vs prime sum vs random rune labelings ==")
cnt_F = np.bincount(np.r_[np.flatnonzero(c == 0)], minlength=0)
s1 = (ws + L) % 2
sp = np.add.reduceat(P[c], first) % 2
pr(f"   agreement of class labels: index vs 1-based {(beta==s1).mean():.3f}, index vs prime {(beta==sp).mean():.3f}, 1-based vs prime {(s1==sp).mean():.3f}")
pr("   note: 1-based parity = index parity + length parity; prime parity = length parity minus the number of F (prime 2) runes, so the 1-based and prime splits are nearly the same split")
def C_stat(cls):
    i = np.flatnonzero(pos >= 5); h = c[i] == c[i-5]; ow = wi[i]
    return h[cls[ow] == 0].sum(), (cls[ow] == 0).sum(), h[cls[ow] == 1].sum(), (cls[ow] == 1).sum()
def E_quick(cls, which=0, RR=200):
    idx = np.flatnonzero(cls == which)
    real = E_stats(X, idx, [splits["all"]])[0, :3].sum()
    nul = np.array([E_stats(class_perm(X, idx), idx, [splits["all"]])[0, :3].sum() for _ in range(RR)])
    return real, (real - nul.mean()) / nul.std()
def F_quick(cls, which=1):
    real = F_stats(X, cls, [splits["all"]], which=which)
    # analytic-ish null: expected = sum over pairs of P(same first rune) from class first-rune distribution
    return real
for nm, cls in (("index sum", beta), ("1-based sum", s1), ("prime sum", sp)):
    a, ta, b, tb = C_stat(cls)
    Er0, Ez0 = E_quick(cls, 0); Er1, Ez1 = E_quick(cls, 1)
    Fo = run_F(cls, nm, which=1, RR=500, quiet=True)["all"]; Fe = run_F(cls, nm, which=0, RR=500, quiet=True)["all"]
    pr(f"   {nm:12s}  C: class0 {a}/{ta} ({a/ta:.3f}), class1 {b}/{tb} ({b/tb:.3f}) | E places0-2 z: class0 {Ez0:+.2f}, class1 {Ez1:+.2f} | F first-rune equal: class1 {Fo[0]}/{Fo[1]} (null {Fo[2]:.1f}, P {Fo[3]:.4f}), class0 {Fe[0]}/{Fe[1]} (null {Fe[2]:.1f}, P {Fe[3]:.4f})")
# random binary labelings of the 29 runes: how special is index parity?
pr("   random labelings (each rune gets a random bit, word class = parity of the bit sum); 400 labelings:")
rows = []
lab_idx = np.arange(N) % 2
for t in range(400):
    lab = rng.integers(0, 2, N) if t else lab_idx
    cls = np.add.reduceat(lab[c], first) % 2
    a, ta, b, tb = C_stat(cls)
    # C contrast: z of the difference of proportions
    p0, p1 = a / ta, b / tb; pp = (a + b) / (ta + tb); zc = abs(p0 - p1) / np.sqrt(pp * (1 - pp) * (1/ta + 1/tb))
    f1 = F_stats(X, cls, [splits["all"]], which=1); f0 = F_stats(X, cls, [splits["all"]], which=0)
    # flat-ish expectation for F: pairs * sum of squared first-rune frequencies within class
    def fexp(which):
        q = np.flatnonzero(cls == which); fr = np.bincount(X[q, 0], minlength=N) / len(q); return (fr**2).sum()
    zf = min((f1[0] - f1[1]*fexp(1)) / np.sqrt(f1[1]*fexp(1)), (f0[0] - f0[1]*fexp(0)) / np.sqrt(f0[1]*fexp(0)))
    rows.append((zc, zf, f1[0], f1[1], f0[0], f0[1]))
rows = np.array(rows)
pr(f"   index parity: C contrast |z| {rows[0,0]:.2f}, F min z {rows[0,1]:.2f}")
pr(f"   random labelings: C |z| >= index value in {(rows[1:,0] >= rows[0,0]).mean():.3f} of labelings (median {np.median(rows[1:,0]):.2f}, 95% {np.quantile(rows[1:,0],.95):.2f}); F min z <= index value in {(rows[1:,1] <= rows[0,1]).mean():.3f} (median {np.median(rows[1:,1]):.2f}, 5% {np.quantile(rows[1:,1],.05):.2f})")
# labelings that are 'near' index parity: flip one rune's label
pr("   single-rune flips of the index-parity labeling (C contrast |z| / F min z):")
line = ""
for r_ in range(N):
    lab = lab_idx.copy(); lab[r_] ^= 1; cls = np.add.reduceat(lab[c], first) % 2
    a, ta, b, tb = C_stat(cls); p0, p1 = a / ta, b / tb; pp = (a + b) / (ta + tb); zc = abs(p0 - p1) / np.sqrt(pp * (1 - pp) * (1/ta + 1/tb))
    line += f" {lp.LAT[r_]}:{zc:.1f}"
pr("  " + line)

# ---------------- I: carrier words ------------------------------------------------------
pr("\n== I. carrier words for B/C and D ==")
def word_hits(g, fn):
    i = np.flatnonzero(pos >= g); h = fn(c[i], c[i-g]); return np.bincount(wi[i][h], minlength=nw), np.bincount(wi[i], minlength=nw)
hB, tB = word_hits(5, eqf); hD, tD = word_hits(6, Df)
def wstr(q): return "-".join(lp.LAT[v] for v in c[first[q]:first[q]+L[q]])
for nm, h, t in (("B (lag5 equal)", hB, tB), ("D (lag6 c+2c'=24)", hD, tD)):
    multi = np.flatnonzero(h >= 2)
    pr(f"   {nm}: total hits {h.sum()} in {np.count_nonzero(h)} words; words with >=2 hits: {len(multi)} carrying {h[multi].sum()} hits")
    for q in multi:
        pr(f"      word {q} sec {wsec[q]} len {L[q]} {'even' if beta[q]==0 else 'odd'}-sum hits {h[q]}/{t[q]}: {wstr(q)}")
    # expected number of words with >=2 hits under shuffle
    mm = []
    for _ in range(300):
        x = shuf_in_word(c); i = np.flatnonzero(pos >= (5 if nm[0]=='B' else 6))
        hh = (eqf if nm[0]=='B' else Df)(x[i], x[i-(5 if nm[0]=='B' else 6)]); hc = np.bincount(wi[i][hh], minlength=nw)
        mm.append(((hc >= 2).sum(), hc[hc >= 2].sum()))
    mm = np.array(mm); pr(f"      shuffle: words with >=2 hits {mm[:,0].mean():.1f}, hits in them {mm[:,1].mean():.1f}")
    g = 5 if nm[0]=='B' else 6; fn = eqf if nm[0]=='B' else Df; i = np.flatnonzero(pos >= g)
    def reduced(x):
        hx = np.bincount(wi[i][fn(x[i], x[i-g])], minlength=nw); keep = hx < 2
        return [hx[keep & (beta == cv)].sum() for cv in (0, 1)] + [hx[keep].sum()]
    real = reduced(c); v = np.array([reduced(shuf_in_word(c)) for _ in range(1000)])
    for k, lab in enumerate(("even-sum", "odd-sum", "all")):
        pr(f"      after dropping words with >=2 hits (same rule applied to each shuffle): {lab:8s} {real[k]} vs shuffle {v[:,k].mean():.1f}+-{v[:,k].std():.1f}  z {(real[k]-v[:,k].mean())/v[:,k].std():+.2f}  P(>=) {(v[:,k]>=real[k]).mean():.4f}")
# fair version: leave-one-out is not possible; instead estimate the rate among words with exactly 1 hit vs pairs
open("C:/Claude/cicada3301/audit_effects.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
