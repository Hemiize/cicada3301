"""If the hot stretches are English under a shift that depends only on the place in the word
(c = p + k_place, or k - p), then the differences between runes at the same place of two words
equal the differences of the plaintext letters, whose distribution is far from flat.  Test: the
non-zero differences of same-place pairs inside hot windows (windows of 8 even-sum words whose
coincidence count is above z = 3; the choice uses the zeros only) scored against the English
difference distribution (log-likelihood ratio against flat).  Controls: cold windows; random
non-zero differences; Emerson enciphered with such a key.  Also scaled differences (affine)."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
from words2 import text_words, rune_spell
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]; sec = Ly["sec"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L); ws = np.add.reduceat(c, first); beta = ws % 2
M = 8; PAD = -1; W = 8
def table(words):
    X = np.full((len(words), M), PAD)
    for k, r in enumerate(words): X[k, :min(len(r), M)] = r[:M]
    return X
X = table([c[first[k]:first[k] + L[k]] for k in range(nw)])
ev = np.flatnonzero(beta == 0); Y = X[ev]; ne = len(ev)
# English difference distribution per place (0..4+), every second word, pairs up to 7 apart
def eng_words(rel, a=3000, b=40000):
    Wd = [list(rune_spell(x)) for x in text_words(os.path.join(ROOT, rel))[a:b]]; return [x for x in Wd if x]
def diffs(Z, lo=1, hi=W - 1, mask=None):
    out = [[] for _ in range(M)]
    for g in range(lo, hi + 1):
        a, b = Z[:-g], Z[g:]; ok = (a != PAD) & (b != PAD)
        if mask is not None: ok &= (mask[:-g] & mask[g:])[:, None]
        for p in range(M): out[p].append(((b[:, p] - a[:, p]) % 29)[ok[:, p]])
    return [np.concatenate(x) for x in out]
E = table(eng_words("data/texts/emerson_essays1.txt"))[::2]; E2 = table(eng_words("downloads/mabinogion/pg5160.txt"))[::2]
DE = []
for p in range(M):
    h = np.bincount(np.r_[diffs(E)[p], diffs(E2)[p]], minlength=29).astype(float); h = h + h[(-np.arange(29)) % 29]; h[0] = 0; h = (h + 1) / (h + 1)[1:].sum(); h[0] = 1; DE.append(h)
DE = np.array(DE)
print("English, share of the non-zero differences, place 0 (flat 3.57 %): " + " ".join(f"{100 * v:.1f}" for v in DE[0][1:]))
print("   information per pair against flat (nats), places 0..5: " + " ".join(f"{(DE[p][1:] * np.log(DE[p][1:] * 28)).sum():.3f}" for p in range(6)))
def llr(dl, mult=1):
    s = 0.0; n = 0
    for p in range(M):
        d = dl[p]; d = d[d != 0]; d = (d * mult) % 29; s += np.log(DE[p][d] * 28).sum(); n += len(d)
    return s, n
def hot_mask(Z, cut):
    tot = np.zeros(len(Z) - W + 1)
    for g in range(1, W):
        a, b = Z[:-g], Z[g:]; e = ((a == b) & (a != PAD) & (b != PAD)).sum(1).astype(float); cs = np.r_[0, np.cumsum(e)]
        tot += cs[np.arange(len(Z) - W + 1) + W - g] - cs[np.arange(len(Z) - W + 1)]
    return tot
rng = np.random.default_rng(17)
Ls = L[ev]
def perm(Z):
    Q = Z.copy()
    for l in np.unique(Ls):
        ix = np.flatnonzero(Ls == l); Q[ix] = Z[rng.permutation(ix)]
    return Q
T = hot_mask(Y, 0); nulls = np.array([hot_mask(perm(Y), 0) for _ in range(300)]); z = (T - nulls.mean(0)) / np.maximum(nulls.std(0), 1e-9)
def null_llr(n, mult=1, reps=400):
    # random non-zero differences with the same numbers per place
    out = []
    for _ in range(reps):
        s = 0.0
        for p in range(M):
            if n[p]: s += np.log(DE[p][rng.integers(1, 29, n[p])] * 28).sum()
        out.append(s)
    return np.mean(out), np.std(out)
for cut in (4.0, 3.0, 2.5, 2.0):
    hot = np.zeros(ne, bool)
    for s in np.flatnonzero(z > cut): hot[s:s + W] = True
    dl = diffs(Y, mask=hot); s, n = llr(dl); npl = [int((d != 0).sum()) for d in dl]; mu, sd = null_llr(npl)
    line = f"hot windows above z = {cut}: {hot.sum()} even-sum words, {n} non-zero same-place differences; score {s:+.1f}; random differences {mu:+.1f} ± {sd:.1f}; z {(s - mu) / sd:+.2f}"
    best = max(((llr(dl, m)[0], m) for m in range(2, 15)))
    print(line + f"; best scaled difference (x{best[1]}): {best[0]:+.1f}")
    cold = ~hot; dl = diffs(Y, mask=cold); s, n = llr(dl); npl = [int((d != 0).sum()) for d in dl]; mu, sd = null_llr(npl, reps=100)
    print(f"   cold rest: {n} differences; score {s:+.1f}; random {mu:+.1f} ± {sd:.1f}; z {(s - mu) / sd:+.2f}")
# control: Emerson with a place key, same selection of hot windows by zeros
Ec = table(eng_words("data/texts/emerson_essays1.txt", 50000, 53000))[::2][:ne]; key = rng.integers(0, 29, 5)
Ek = np.where(Ec != PAD, (Ec + key[np.arange(M) % 5]) % 29, PAD)
dl = diffs(Ek); s, n = llr(dl); npl = [int((d != 0).sum()) for d in dl]; mu, sd = null_llr(npl, reps=100)
print(f"control (Emerson, one shift per place, every second word, all {len(Ek)} words): {n} differences; score {s:+.1f}; random {mu:+.1f} ± {sd:.1f}; z {(s - mu) / sd:+.1f}; per pair {s / n:.3f} nats")
# control 2: 12 % of windows English under place shifts, the rest noise; selection by zeros as for the real text
Zc = rng.integers(0, 29, Y.shape); Zc[Y == PAD] = PAD; src = table(eng_words("data/texts/emerson_essays1.txt", 60000, 90000))[::2]
pos = 0
for s0 in range(0, ne - W, W):
    if rng.random() < 0.12:
        blk = np.full((W, M), PAD); k = rng.integers(0, 29, 5)
        for i in range(W):
            # take an English word of the same length
            while (src[pos] != PAD).sum() != (Y[s0 + i] != PAD).sum(): pos += 1
            blk[i] = np.where(src[pos] != PAD, (src[pos] + k[np.arange(M) % 5]) % 29, PAD); pos += 1
        Zc[s0:s0 + W] = blk
Tc = hot_mask(Zc, 0); zc = (Tc - nulls.mean(0)) / np.maximum(nulls.std(0), 1e-9)
for cut in (3.0, 2.0):
    hot = np.zeros(ne, bool)
    for s in np.flatnonzero(zc > cut): hot[s:s + W] = True
    dl = diffs(Zc, mask=hot); s, n = llr(dl); npl = [int((d != 0).sum()) for d in dl]; mu, sd = null_llr(npl, reps=200)
    print(f"control 2 (12 % of the windows English under place shifts, rest noise), hot windows above z = {cut}: {hot.sum()} words, {n} differences; score {s:+.1f}; random {mu:+.1f} ± {sd:.1f}; z {(s - mu) / sd:+.2f}")
