"""Task B: new discriminating predictions of three candidate mechanisms, each with a null and a planted control.

T1  'odd-sum words are chaff that copies the length of a real (even-sum) word near it'
    statistic: number of odd-sum words that have an even-sum word of the same length within +-k text words.
    null: lengths permuted among the slots of the same parity (whole text) and, second null, inside the sentence.
    control: the real text with each odd-sum word's length replaced by the length of a random even-sum word
    within +-3 (if any).
T2  'real and chaff words come in pairs (1:1 interleaving)'
    statistic: variance of the number of even-sum words in each sentence and in blocks of m words (under-dispersion).
    null: parity labels permuted (whole text).  control: parity drawn as random-order pairs (E,O) along the text.
T3  'the parity flag is set by a fix-up rune at a fixed place' / 'place 0 of even-sum words is an indicator'
    statistic: echo rate (rune = rune 5 later) in even-sum words by place of the pair (0-5, 1-6, ...) and for pairs
    that contain the last rune.  control: English words under five fresh alphabets, made even by +1 on the last rune.
T4  'first rune of an odd-sum word is a key indicator: same (length, first rune) => same key'
    statistic: agreement at places >= 1 between odd-sum words of equal length and equal first rune (any distance)
    against equal length and different first rune.  control: planted text in which (length, first rune) selects the key.
"""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK, agx_lib

OUT = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "agq_b_tests.txt"), "w", encoding="utf-8")
def P(*a):
    s = " ".join(str(x) for x in a); print(s); OUT.write(s + "\n"); OUT.flush()

N = 29
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]; clw = Ly["cl"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L)
ws = np.add.reduceat(c, first); beta = ws % 2; wcl = clw[first]
rng = np.random.default_rng(77)

# ---------------- T1 -----------------
def t1_stat(Lx, bx, k):
    hit = 0
    for q in np.flatnonzero(bx == 1):
        lo, hi = max(0, q - k), min(nw, q + k + 1)
        nb = np.arange(lo, hi); nb = nb[(nb != q) & (bx[nb] == 0)]
        hit += bool((Lx[nb] == Lx[q]).any())
    return hit
def perm_parity_slots(Lx, bx):
    Ly_ = Lx.copy()
    for par in (0, 1):
        idx = np.flatnonzero(bx == par); Ly_[idx] = Lx[rng.permutation(idx)]
    return Ly_
sent = {}
for q in range(nw): sent.setdefault(wcl[q], []).append(q)
sent = [np.array(v) for v in sent.values()]
def perm_in_sentence(Lx, bx):
    Ly_ = Lx.copy()
    for s in sent:
        for par in (0, 1):
            idx = s[bx[s] == par]
            if len(idx) > 1: Ly_[idx] = Lx[rng.permutation(idx)]
    return Ly_
Lctl = L.copy()
for q in np.flatnonzero(beta == 1):
    nb = np.arange(max(0, q - 3), min(nw, q + 4)); nb = nb[beta[nb] == 0]
    if len(nb): Lctl[q] = L[rng.choice(nb)]
P("T1 chaff copies a nearby real word's length: odd-sum words with an even-sum word of equal length within +-k")
for k in (1, 2, 3, 5):
    for nm, Lx in (("real", L), ("control", Lctl)):
        r = t1_stat(Lx, beta, k)
        n1 = np.array([t1_stat(perm_parity_slots(Lx, beta), beta, k) for _ in range(200)])
        n2 = np.array([t1_stat(perm_in_sentence(Lx, beta), beta, k) for _ in range(200)])
        P(f"   k={k} {nm:7s}: {r:4d}   null(whole text) {n1.mean():7.1f} +- {n1.std():4.1f} z {(r - n1.mean()) / n1.std():+5.2f}"
          f"   null(in sentence) {n2.mean():7.1f} +- {n2.std():4.1f} z {(r - n2.mean()) / n2.std():+5.2f}")
# also equal-length adjacency of all ordered class pairs at distance 1..3 (whole-text null)
P("   equal length at distance d (pairs), by class pair, real vs null (lengths permuted within parity class):")
def eqcount(Lx, d, pa, pb):
    a = np.arange(nw - d); b = a + d; m = (beta[a] == pa) & (beta[b] == pb); return (Lx[a] == Lx[b])[m].sum()
for d in (1, 2, 3):
    row = []
    for pa, pb, nm in ((0, 0, "EE"), (0, 1, "EO"), (1, 0, "OE"), (1, 1, "OO")):
        r = eqcount(L, d, pa, pb); nn = np.array([eqcount(perm_parity_slots(L, beta), d, pa, pb) for _ in range(300)])
        row.append(f"{nm} {r} ({nn.mean():.1f}, z {(r - nn.mean()) / nn.std():+.2f})")
    P(f"     d={d}: " + "  ".join(row))

# ---------------- T2 -----------------
def disp(bx):
    v = []
    v.append(sum(((1 - bx[s]).sum() - len(s) / 2) ** 2 for s in sent))
    for m in (2, 4, 6, 10, 20):
        k = (nw // m) * m; e = (1 - bx[:k]).reshape(-1, m).sum(1); v.append(((e - m / 2) ** 2).sum())
    return np.array(v, float)
bctl = np.empty(nw, int)
for i in range(0, nw - 1, 2):
    bctl[i:i + 2] = rng.permutation([0, 1])
bctl[-1] = rng.integers(2)
P("\nT2 1:1 pairing of even/odd words: sum of squared deviations of #even from half (sentence; blocks of 2,4,6,10,20 words)")
for nm, bx in (("real", beta), ("control", bctl)):
    r = disp(bx); nn = np.array([disp(rng.permutation(bx)) for _ in range(1000)])
    P(f"   {nm:7s}: " + "  ".join(f"{lab} {r[i]:.0f} ({nn[:, i].mean():.0f} +- {nn[:, i].std():.0f}, z {(r[i] - nn[:, i].mean()) / nn[:, i].std():+.2f})"
                               for i, lab in enumerate(("sent", "m2", "m4", "m6", "m10", "m20"))))
P(f"   counts: even {int((beta == 0).sum())}, odd {int((beta == 1).sum())}")

# ---------------- T3 -----------------
def echo_by_place(words_runes, flag):
    """equal pairs (j, j+5) by j; and pairs containing the last rune."""
    eq = np.zeros(9); tot = np.zeros(9); eql = [0, 0]; eqn = [0, 0]
    for x, f in zip(words_runes, flag):
        if not f: continue
        n = len(x)
        for j in range(n - 5):
            e = x[j] == x[j + 5]
            if j < 9: eq[j] += e; tot[j] += 1
            if j + 5 == n - 1: eql[0] += e; eql[1] += 1
            else: eqn[0] += e; eqn[1] += 1
    return eq, tot, eql, eqn
words = [c[first[q]:first[q] + L[q]] for q in range(nw)]
eq, tot, eql, eqn = echo_by_place(words, beta == 0)
P("\nT3 echo by place in even-sum words (pair j, j+5): equal / pairs")
P("   real: " + "  ".join(f"j{j}: {int(eq[j])}/{int(tot[j])}" for j in range(6)) + f"   pairs ending on the last rune {eql[0]}/{eql[1]} ({eql[0] / eql[1] * 100:.1f} %), other pairs {eqn[0]}/{eqn[1]} ({eqn[0] / eqn[1] * 100:.1f} %)")
# null for the split last/other: shuffle the echo outcome labels? use binomial: p_other
from math import comb
p = eqn[0] / eqn[1]; n_ = eql[1]
cdf = sum(comb(n_, i) * p ** i * (1 - p) ** (n_ - i) for i in range(eql[0] + 1))
P(f"   P(last-rune pairs <= {eql[0]} | rate of other pairs) = {cdf:.3f}")
# control: English tokens under five fresh alphabets per word, fix-up +1 on the last rune when the sum is odd
tok = agx_lib.english_tokens()
sel = [tok[i] for i in rng.choice(len(tok), 2 * nw, replace=False)]
for mode in ("fix-up last rune", "no fix-up (free key choice)"):
    cw = []; fl = []
    for x in sel:
        al = [rng.permutation(N) for _ in range(5)]
        y = np.array([al[j % 5][v] for j, v in enumerate(x)])
        if mode.startswith("fix"):
            if y.sum() % 2: y[-1] = (y[-1] + 1) % N
            cw.append(y); fl.append(True)
        else:
            for _ in range(50):
                if y.sum() % 2 == 0: break
                al = [rng.permutation(N) for _ in range(5)]; y = np.array([al[j % 5][v] for j, v in enumerate(x)])
            cw.append(y); fl.append(y.sum() % 2 == 0)
    eq2, tot2, eql2, eqn2 = echo_by_place(cw, fl)
    P(f"   control ({mode}): last-rune pairs {eql2[0]}/{eql2[1]} ({eql2[0] / max(eql2[1], 1) * 100:.1f} %), other {eqn2[0]}/{eqn2[1]} ({eqn2[0] / eqn2[1] * 100:.1f} %)")

# ---------------- T4 -----------------
def t4(wds, Lx, bx):
    """odd-sum words, equal length >= 3: agreement at places 1..L-1, same first rune vs different first rune."""
    same = [0, 0]; diff = [0, 0]
    by = {}
    for q in np.flatnonzero((bx == 1) & (Lx >= 3)): by.setdefault(Lx[q], []).append(q)
    for Lc, idx in by.items():
        M = np.array([wds[q] for q in idx]); f0 = M[:, 0]
        for i in range(len(idx)):
            ag = (M[i + 1:, 1:] == M[i, 1:]).sum(1); s = f0[i + 1:] == f0[i]
            same[0] += ag[s].sum(); same[1] += s.sum() * (Lc - 1); diff[0] += ag[~s].sum(); diff[1] += (~s).sum() * (Lc - 1)
    return same, diff
s, d = t4(words, L, beta)
P("\nT4 odd-sum words, equal length >= 3, anywhere in the text: agreement at places 1.. given same / different first rune")
P(f"   real: same first rune {s[0]}/{s[1]} ({s[0] / s[1] * 100:.2f} %), different {d[0]}/{d[1]} ({d[0] / d[1] * 100:.2f} %)")
se = np.sqrt(d[0] / d[1] * (1 - d[0] / d[1]) / s[1]); P(f"   z (binomial on the same-first-rune cell) {(s[0] / s[1] - d[0] / d[1]) / se:+.2f}")
# control: odd-sum words replaced by English words whose places >= 1 use a key chosen by (length, random indicator)
keys = {}
ctl = list(words)
pool = [x for x in tok if len(x) >= 2]
for q in np.flatnonzero(beta == 1):
    x = pool[rng.integers(len(pool))]
    while len(x) != L[q]: x = pool[rng.integers(len(pool))]
    ind = rng.integers(N); k = keys.setdefault((L[q], ind), [rng.permutation(N) for _ in range(5)])
    ctl[q] = np.r_[ind, [k[j % 5][v] for j, v in enumerate(x[1:])]] if L[q] > 1 else np.array([ind])
s, d = t4(ctl, L, beta)
se = np.sqrt(d[0] / d[1] * (1 - d[0] / d[1]) / s[1])
P(f"   control: same {s[0]}/{s[1]} ({s[0] / s[1] * 100:.2f} %), different {d[0]}/{d[1]} ({d[0] / d[1] * 100:.2f} %), z {(s[0] / s[1] - d[0] / d[1]) / se:+.2f}")
OUT.close()
