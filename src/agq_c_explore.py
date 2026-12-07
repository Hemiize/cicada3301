"""Task C: the first-rune avoidance among nearby odd-sum words of equal length.
(a) recount; (b) which window variable carries it (text words, runes, odd words between);
(c) feature scan: is the hole exactly (length, first rune) or a wider relation;
(d) chains inside a length class: agreement by rank gap and text distance (dealing / toggle / deck);
(e) the rebound at 6-7: triples a < m < b with m inside both windows;
(f) first-rune distribution of odd-sum words given the first runes of the recent same-length odd words.
Null: words permuted among slots of the same parity and length (keeps lengths, parity and
place of every class; destroys the content pairing)."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK

OUT = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "agq_c_explore.txt"), "w", encoding="utf-8")
def P(*a):
    s = " ".join(str(x) for x in a); print(s); OUT.write(s + "\n"); OUT.flush()

N = 29
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L)
ws = np.add.reduceat(c, first); beta = ws % 2
c0 = c[first]; cl = c[first + L - 1]; c1 = np.where(L > 1, c[np.minimum(first + 1, len(c) - 1)], -1)
rng = np.random.default_rng(2026)
groups = {}
for q in range(nw): groups.setdefault((beta[q], L[q]), []).append(q)
groups = [np.array(g) for g in groups.values()]
def perm():
    p = np.arange(nw)
    for g in groups: p[g] = g[rng.permutation(len(g))]
    return p
NP = 1000
perms = [perm() for _ in range(NP)]

# pairs of odd-sum words, equal length, up to 15 text words apart
A = []; B = []
for d in range(1, 16):
    a = np.arange(nw - d); b = a + d; m = (beta[a] == 1) & (beta[b] == 1) & (L[a] == L[b])
    A.append(a[m]); B.append(b[m])
A = np.concatenate(A); B = np.concatenate(B); D = B - A
rdist = first[B] - first[A]                                  # runes between word starts
oddbetween = np.array([beta[a + 1:b].sum() for a, b in zip(A, B)])
samelen_between = np.array([((L[a + 1:b] == L[a]) & (beta[a + 1:b] == 1)).sum() for a, b in zip(A, B)])

def agree(p, a=A, b=B): return c0[p[a]] == c0[p[b]]
real = agree(np.arange(nw)); nul = np.array([agree(p) for p in perms])

P("(a) odd-odd equal length, first rune equal, by text distance d: real / pairs, null mean")
for d in range(1, 16):
    m = D == d
    P(f"   d={d:2d}: {real[m].sum():3d} / {m.sum():4d}   null {nul[:, m].sum(1).mean():5.2f} +- {nul[:, m].sum(1).std():4.2f}")
m5 = D <= 5
P(f"   d 1-5 total: {real[m5].sum()} / {m5.sum()}  null {nul[:, m5].sum(1).mean():.2f} +- {nul[:, m5].sum(1).std():.2f}  P(<=) {(nul[:, m5].sum(1) <= real[m5].sum()).mean():.4f}")

P("\n(b) window variable. Agreements in cells of text distance (1-5 / 6-15) x rune distance bins")
bins = [0, 10, 15, 20, 25, 30, 40, 60, 200]
for lo, hi, nm in ((1, 5, "d 1-5"), (6, 15, "d 6-15")):
    row = []
    for i in range(len(bins) - 1):
        m = (D >= lo) & (D <= hi) & (rdist > bins[i]) & (rdist <= bins[i + 1])
        row.append(f"r({bins[i]},{bins[i+1]}]: {real[m].sum()}/{m.sum()} ({nul[:, m].sum(1).mean():.1f})")
    P(f"   {nm}: " + "  ".join(row))
P("   by number of odd-sum words strictly between (all pairs up to 15 apart):")
for k in range(0, 8):
    m = oddbetween == k
    lo = m & (D <= 5); hi = m & (D > 5)
    P(f"     k={k}: d<=5 {real[lo].sum()}/{lo.sum()} ({nul[:, lo].sum(1).mean():.1f})   d>5 {real[hi].sum()}/{hi.sum()} ({nul[:, hi].sum(1).mean():.1f})")
P("   rank gap inside the (odd, length) class x text distance:")
for g in range(0, 4):
    m = samelen_between == g
    lo = m & (D <= 5); hi = m & (D > 5)
    P(f"     same-class words between={g}: d<=5 {real[lo].sum()}/{lo.sum()} ({nul[:, lo].sum(1).mean():.1f})   d>5 {real[hi].sum()}/{hi.sum()} ({nul[:, hi].sum(1).mean():.1f})")
# logistic-free comparison: likelihood of 'zero rate inside window W, flat outside' for windows in words and in runes
P("   best window: log-likelihood of a two-rate model (rate inside, rate outside) for windows in text words and runes")
def ll(mask):
    tot = 0.0
    for mm in (mask, ~mask):
        k = real[mm].sum(); n = mm.sum()
        if n == 0: continue
        p = min(max(k / n, 1e-9), 1 - 1e-9); tot += k * np.log(p) + (n - k) * np.log(1 - p)
    return tot
base = ll(np.zeros(len(D), bool))
for W in range(2, 10): P(f"     words <= {W}: gain {ll(D <= W) - base:6.2f}   inside {real[D <= W].sum()}/{(D <= W).sum()}")
for R in (12, 16, 20, 24, 28, 32, 40): P(f"     runes <= {R}: gain {ll(rdist <= R) - base:6.2f}   inside {real[rdist <= R].sum()}/{(rdist <= R).sum()}")

P("\n(c) feature scan, odd-odd pairs up to 5 words apart: equality of word features, equal / different length")
def feats(p):
    q = p
    s = ws[q] % N
    return {
        "first": c0[q], "second": c1[q], "last": cl[q], "sum mod 29": s,
        "first+second": (c0[q] + c1[q]) % N, "second-first": (c1[q] - c0[q]) % N,
        "last-first": (cl[q] - c0[q]) % N, "first+L": (c0[q] + L[q]) % N, "first-L": (c0[q] - L[q]) % N,
        "first+last": (c0[q] + cl[q]) % N, "sum-first": (ws[q] - c0[q]) % N, "first*pos": c0[q] % 2,
    }
AA = []; BB = []
for d in range(1, 6):
    a = np.arange(nw - d); b = a + d; m = (beta[a] == 1) & (beta[b] == 1); AA.append(a[m]); BB.append(b[m])
AA = np.concatenate(AA); BB = np.concatenate(BB); EQ = L[AA] == L[BB]; ok2 = (L[AA] > 1) & (L[BB] > 1)
fr = feats(np.arange(nw)); fn = [feats(p) for p in perms[:400]]
for k in fr:
    if k == "first*pos": continue
    for lab, msk in (("equal", EQ & ok2), ("different", ~EQ & ok2)):
        r = (fr[k][AA] == fr[k][BB])[msk].sum()
        nn = np.array([(f[k][AA] == f[k][BB])[msk].sum() for f in fn])
        P(f"   {k:13s} {lab:9s}: {r:4d} / {msk.sum():5d}   null {nn.mean():6.1f} +- {nn.std():4.1f}   z {(r - nn.mean()) / max(nn.std(), 1e-9):+5.2f}")

P("\n(d) first runes of odd-sum words as sequences per length class: repeats among the last k members of the class")
for Lc in range(1, 11):
    idx = np.flatnonzero((beta == 1) & (L == Lc))
    if len(idx) < 30: continue
    seq = c0[idx]
    row = []
    for k in (1, 2, 3, 5, 10, 29):
        r = sum(seq[i] in set(seq[max(0, i - k):i]) for i in range(1, len(seq)))
        sh = [sum(s[i] in set(s[max(0, i - k):i]) for i in range(1, len(s))) for s in (rng.permutation(seq) for _ in range(200))]
        row.append(f"k{k}: {r} ({np.mean(sh):.1f})")
    P(f"   L={Lc:2d} n={len(idx):3d}: " + "  ".join(row))
    if Lc in (3, 4, 5):
        P("      sequence (first runes, gap in text words before each): " + " ".join(f"{lp.LAT[v]}" + (f"/{g}" if g <= 5 else "") for v, g in zip(seq[:60], np.r_[99, np.diff(idx)][:60])))

P("\n(e) rebound: odd-odd equal-length pairs (a,b) 6-7 words apart, split by whether a same-class word m sits inside both windows")
for lo, hi in ((6, 7), (6, 10)):
    for flag in (True, False):
        sel = []
        for i in np.flatnonzero((D >= lo) & (D <= hi)):
            a, b = A[i], B[i]
            mids = [m for m in range(a + 1, b) if beta[m] == 1 and L[m] == L[a] and m - a <= 5 and b - m <= 5]
            if bool(mids) == flag: sel.append(i)
        sel = np.array(sel, int)
        P(f"   d {lo}-{hi}, bridging word {'present' if flag else 'absent '}: {real[sel].sum()}/{len(sel)}  null {nul[:, sel].sum(1).mean():.2f} +- {nul[:, sel].sum(1).std():.2f}")

P("\n(f) is the avoided set exactly the recent same-length odd first runes? For each odd word with k forbidden runes (distinct first")
P("    runes of same-length odd words up to 5 words before), the share that hits the forbidden set, and same for even words")
for par in (1, 0):
    hits = 0; exp = 0.0; n = 0
    for q in range(nw):
        if beta[q] != par: continue
        F = {c0[m] for m in range(max(0, q - 5), q) if beta[m] == 1 and L[m] == L[q]}
        if not F: continue
        n += 1; hits += c0[q] in F; exp += len(F) / N
    P(f"   target {'odd ' if par else 'even'}: words with a non-empty set {n}, hits {hits}, flat expectation {exp:.1f}")
# forbidden set built from EVEN same-length words, target odd
hits = 0; exp = 0.0; n = 0
for q in range(nw):
    if beta[q] != 1: continue
    F = {c0[m] for m in range(max(0, q - 5), q) if beta[m] == 0 and L[m] == L[q]}
    if not F: continue
    n += 1; hits += c0[q] in F; exp += len(F) / N
P(f"   target odd, set from EVEN same-length words: {n} words, hits {hits}, flat {exp:.1f}")
OUT.close()
