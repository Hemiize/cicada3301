"""Independent audit, part 3: mechanism simulations on English rune text.
M1  stream key (flat iid stand-in for any PRNG / totient stream), c = p + k, plus a doubles retry rule.
M2  two-mode word cipher: even-mode words get five fresh scrambled alphabets cycling with the place
    (place j uses alphabet j mod 5), odd-mode words get a fresh scrambled alphabet at every place;
    the mode is written into the parity of the word's index sum (last rune redrawn until it fits);
    doubles retry; optional reuse of the previous even-mode alphabets (r) for between-word sharing.
M2a as M2 but additive (five fresh shifts per word), to show what the difference-profile test sees.
Output: audit_sim.txt"""
import sys
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, "C:/Claude/cicada3301/src")
import cumsum_key as CK, agx_lib

N = 29
rng = np.random.default_rng(3301)
out = []
def pr(*a):
    s = " ".join(str(x) for x in a); print(s); out.append(s)

toks = agx_lib.english_tokens()
el = np.array([len(t) for t in toks])

Ly = CK.layout(); creal = Ly["c"].astype(int); wreal = Ly["w"] - Ly["w"][0]

def measure(c, wi, label):
    n = len(c); L = np.bincount(wi); nw = len(L); first = np.r_[0, np.cumsum(L)[:-1]]; pos = np.arange(n) - first[wi]
    beta = np.add.reduceat(c, first) % 2
    dbl = (c[1:] == c[:-1]).mean() * 100
    cnt = np.bincount(c, minlength=N); chi = ((cnt - n / N) ** 2 / (n / N)).sum()
    i = np.flatnonzero(pos >= 5); h = c[i] == c[i - 5]; ow = wi[i]
    l5 = h.mean() * 100; l5e = h[beta[ow] == 0].mean() * 100; l5o = h[beta[ow] == 1].mean() * 100
    prof = []
    for g in (2, 3, 4, 6):
        k = np.flatnonzero(pos >= g); prof.append((c[k] == c[k - g]).mean() * 100)
    # non-zero lag-5 difference chi2 in even-sum words (flat = scrambled; English-shaped = additive)
    m = beta[ow] == 0; d = (c[i] - c[i - 5])[m] % N; hh = np.bincount(d, minlength=N)[1:]
    chid = ((hh - hh.mean()) ** 2 / hh.mean()).sum()
    # F: odd-odd equal length within 5 words, first rune equal; E-like: even-even within 6 even words, places 0-2
    X = np.full((nw, 3), -1)
    for q in range(nw): X[q, :min(L[q], 3)] = c[first[q]:first[q] + min(L[q], 3)]
    fh = ft = 0
    for dd in range(1, 6):
        a = np.arange(nw - dd); b = a + dd; mm = (L[a] == L[b]) & (beta[a] == 1) & (beta[b] == 1)
        fh += (X[a, 0] == X[b, 0])[mm].sum(); ft += mm.sum()
    ev = np.flatnonzero(beta == 0)
    def eshare(perm):
        Y = X[ev][perm]; s = 0
        for k in range(1, 7):
            a, b = Y[:-k], Y[k:]; s += ((a == b) & (a != -1)).sum()
        return s
    ereal = eshare(np.arange(len(ev)))
    Le = L[ev]; enul = []
    for _ in range(30):
        p = np.arange(len(ev))
        for l in np.unique(Le):
            g = np.flatnonzero(Le == l); p[g] = g[rng.permutation(len(g))]
        enul.append(eshare(p))
    pr(f"{label:44s} doubles {dbl:5.2f}%  count chi2 {chi:6.1f}  lag5 all {l5:5.2f}% even {l5e:5.2f}% odd {l5o:5.2f}%  lags2,3,4,6 " +
       " ".join(f"{x:.2f}" for x in prof) + f"  diff-chi2(even) {chid:5.1f}  F {fh}/{ft} (flat {ft/N:.1f})  E ratio {ereal/np.mean(enul):.3f}")

pr("reference values (Liber Primus 7-15): doubles 0.66%, lag5 all 4.94% even 6.93% odd 2.95%, lags 2,3,4,6 = 3.49 3.72 4.05 2.48, diff-chi2(even) 19.2 (df 27), F 2/529, E ratio 1.166")
measure(creal, wreal, "Liber Primus (recomputed by the same code)")

def chunk():
    s = rng.integers(0, len(toks) - 4000)
    k = s; tot = 0; sel = []
    while tot < 12956:
        sel.append(toks[k]); tot += len(toks[k]); k += 1
    return sel

def M1(words, q=0.83):
    p = np.concatenate(words); wi = np.repeat(np.arange(len(words)), [len(x) for x in words])
    c = np.empty_like(p); prev = -1
    for i, v in enumerate(p):
        x = (v + rng.integers(N)) % N
        while x == prev and rng.random() < q:
            x = (v + rng.integers(N)) % N
        c[i] = x; prev = x
    return c, wi

def M2(words, q=0.83, r=0.0, additive=False, flag=True, cyc_share=0.5):
    cs = []; prev = -1; last_al = None
    for wd in words:
        Lw = len(wd); mode = 0 if rng.random() < cyc_share else 1
        if mode == 0:
            if last_al is not None and rng.random() < r: al = last_al
            else:
                al = [rng.integers(N) for _ in range(5)] if additive else [rng.permutation(N) for _ in range(5)]
                last_al = al
            A = [al[j % 5] for j in range(Lw)]
        else:
            A = [rng.integers(N) for _ in range(Lw)] if additive else [rng.permutation(N) for _ in range(Lw)]
        x = np.array([(wd[j] + A[j]) % N if additive else A[j][wd[j]] for j in range(Lw)])
        for j in range(Lw):
            pv = prev if j == 0 else x[j - 1]
            while x[j] == pv and rng.random() < q:
                x[j] = rng.integers(N)
        if flag:
            tries = 0
            while x.sum() % 2 != mode and tries < 200:
                x[-1] = rng.integers(N); tries += 1
                if Lw > 1 and x[-1] == x[-2]: x[-1] = (x[-1] + 1) % N
        cs.append(x); prev = x[-1]
    c = np.concatenate(cs); wi = np.repeat(np.arange(len(words)), [len(x) for x in words])
    return c, wi

pr("\nplain English, no cipher:")
ws_ = chunk(); measure(np.concatenate(ws_), np.repeat(np.arange(len(ws_)), [len(x) for x in ws_]), "English plaintext")
pr("\nM1 stream + doubles retry (q = 0.83), 3 runs:")
for _ in range(3): measure(*M1(chunk()), "M1")
pr("\nM2 two-mode, scrambled alphabets, parity flag, retry 0.83, no reuse, 3 runs:")
for _ in range(3): measure(*M2(chunk()), "M2 r=0")
pr("\nM2 with reuse of the previous even-mode alphabets, r = 0.10 / 0.25:")
for r in (0.10, 0.25):
    for _ in range(2): measure(*M2(chunk(), r=r), f"M2 r={r}")
pr("\nM2a additive five shifts per word (what the difference test would see):")
for _ in range(2): measure(*M2(chunk(), additive=True), "M2a additive")
pr("\nM2 without the parity flag (cycle in half of the words, class not marked):")
for _ in range(2): measure(*M2(chunk(), flag=False), "M2 no flag")
pr("\nM2 cycle in all words, no flag (only A+B):")
for _ in range(2): measure(*M2(chunk(), flag=False, cyc_share=1.0), "M2 all words cycle")
open("C:/Claude/cicada3301/audit_sim.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
