"""Words or segments, with replicated controls.  The excess vector over 6 classes (pairs of even-sum words
k = 1..6 apart: both <= 2 runes, one <= 2 & other >= 3, both 3-4, both >= 3 & one >= 5, equal length >= 3
first place, equal length >= 3 last place) is computed for many planted texts of two kinds, each with the
real even-sum words' length sequence:
  W: English tokens (Emerson / Mabinogion, plain spelling) in order, taken as words (lengths resampled to the
     real length sequence by picking, for each slot, the next token of that length from the stream)
  S: consecutive segments of the English letter stream cut to the real length sequence
both enciphered with a random substitution alphabet per place (period 5, restarting at each word), the five
alphabets shared within a fraction f of stretches of 10 words, fresh per word elsewhere; f is calibrated so
the total excess matches the real one.  The real vector is then scored under each kind by a Gaussian with
the replicates' mean and covariance (log-likelihood), and by a nearest-pattern z per class."""
import sys, os; sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, lp, cumsum_key as CK
from words2 import text_words, plain_spell
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L)
beta = np.add.reduceat(c, first) % 2
rng = np.random.default_rng(31)
M = 15; PAD = -1; K = 6
Lreal = L[beta == 0]
CLS = [lambda a, b: (a <= 2) & (b <= 2), lambda a, b: ((a <= 2) ^ (b <= 2)),
       lambda a, b: (a >= 3) & (a <= 4) & (b >= 3) & (b <= 4), lambda a, b: (np.minimum(a, b) >= 3) & (np.maximum(a, b) >= 5)]
NAMES = ["both <= 2", "one <= 2, other >= 3", "both 3-4", "both >= 3, one >= 5", "eq.len first place", "eq.len last place"]
Ls = Lreal
pre = []
for g in range(1, K + 1):
    sel = [f(Ls[:-g], Ls[g:]) for f in CLS]
    eq = np.flatnonzero((Ls[:-g] == Ls[g:]) & (Ls[:-g] >= 3))
    pre.append((g, sel, eq))
def stat(X):
    out = np.zeros(6)
    for g, sel, eq in pre:
        a, b = X[:-g], X[g:]; m = (a == b) & (a != PAD)
        row = m.sum(1)
        for k in range(4): out[k] += row[sel[k]].sum()
        out[4] += (X[eq, 0] == X[eq + g, 0]).sum(); out[5] += (X[eq, Ls[eq] - 1] == X[eq + g, Ls[eq] - 1]).sum()
    return out
groups = [np.flatnonzero(Ls == l) for l in np.unique(Ls)]
def excess(X, nperm=60):
    r = stat(X); acc = np.zeros(6)
    for _ in range(nperm):
        Z = X.copy()
        for ix in groups: Z[ix] = X[rng.permutation(ix)]
        acc += stat(Z)
    return r - acc / nperm
def build(wl):
    X = np.full((len(wl), M), PAD)
    for k, x in enumerate(wl): X[k, :min(len(x), M)] = x[:M]
    return X
def encipher(wl, f):
    out = []; i = 0
    while i < len(wl):
        shared = rng.random() < f
        alph = np.array([rng.permutation(29) for _ in range(5)])
        for x in wl[i:i + 10]:
            A = alph if shared else np.array([rng.permutation(29) for _ in range(5)])
            out.append(A[np.arange(len(x)) % 5, x])
        i += 10
    return out
toks = []
for pth in ("data/texts/emerson_essays1.txt", "downloads/mabinogion/pg5160.txt"):
    toks += [np.array(plain_spell(x)) for x in text_words(pth)]
toks = [x for x in toks if 0 < len(x) <= M]
stream = np.concatenate(toks)
byLpos = {}
for i, x in enumerate(toks): byLpos.setdefault(len(x), []).append(i)
def plaintext(kind):
    if kind == "S":
        p = rng.integers(0, len(stream) - 20000); out = []
        for l in Ls: out.append(stream[p:p + l]); p += l
        return out
    # W: walk the token stream from a random start; for each slot take the next token of the needed length
    s0 = rng.integers(0, len(toks) - 60000); out = []; ptr = {}
    for l in Ls:
        lst = byLpos[l]; k = ptr.get(l)
        if k is None: k = np.searchsorted(lst, s0)
        if k >= len(lst): k = 0
        out.append(toks[lst[k]]); ptr[l] = k + 1
    return out
ev_real = build([c[first[i]:first[i] + L[i]] for i in np.flatnonzero(beta == 0)])
R = excess(ev_real, 1000)
print("real excess: " + "  ".join(f"{n}: {v:+.1f}" for n, v in zip(NAMES, R)) + f"   total(first four) {R[:4].sum():+.1f}")
sys.stdout.flush()
res = {}
for kind in ("W", "S"):
    # calibrate f
    f = 0.2
    for it in range(6):
        tot = np.mean([excess(build(encipher(plaintext(kind), f)), 30)[:4].sum() for _ in range(6)])
        f = float(np.clip(f * R[:4].sum() / max(tot, 1), 0.02, 1)); print(f"   {kind}: calibration step {it}: total {tot:+.1f} -> f {f:.3f}"); sys.stdout.flush()
    reps = np.array([excess(build(encipher(plaintext(kind), f))) for _ in range(120)])
    mu = reps.mean(0); C = np.cov(reps.T) + np.eye(6) * 1e-6
    d = R - mu; ll = -0.5 * d @ np.linalg.solve(C, d) - 0.5 * np.linalg.slogdet(C)[1]
    # also on the first-four-normalised shape (ratios), ignore total
    print(f"== {kind} (f {f:.3f}): replicate mean ± sd and real z per class; Gaussian log-likelihood {ll:.2f}, Mahalanobis^2 {d @ np.linalg.solve(C, d):.2f} (6 df)")
    for k in range(6): print(f"   {NAMES[k]:24s} {mu[k]:+7.1f} ± {reps[:,k].std():5.1f}   real {R[k]:+7.1f}   z {(R[k]-mu[k])/reps[:,k].std():+.2f}")
    res[kind] = (ll, reps)
    sys.stdout.flush()
print(f"log-likelihood ratio segments vs words: {res['S'][0] - res['W'][0]:+.2f}")
# how often does a W replicate look at least as segment-like as the real data (leave-one-out score)?
for kind in ("W", "S"):
    reps = res[kind][1]; muW = res["W"][1].mean(0); CW = np.cov(res["W"][1].T); muS = res["S"][1].mean(0); CS = np.cov(res["S"][1].T)
    def llr(v):
        a = -0.5 * (v - muS) @ np.linalg.solve(CS, v - muS) - 0.5 * np.linalg.slogdet(CS)[1]
        b = -0.5 * (v - muW) @ np.linalg.solve(CW, v - muW) - 0.5 * np.linalg.slogdet(CW)[1]
        return a - b
    v = np.array([llr(x) for x in reps]); print(f"   {kind} replicates: LLR(S vs W) mean {v.mean():+.2f}, share >= real {np.mean(v >= llr(R)):.3f}")
