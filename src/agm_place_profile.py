"""Per-place profile of the same-place sharing between nearby even-sum words (k = 1..6), real vs planted
words (W, f = 0.167) and segments (S, f = 0.264) from agm_word_or_segment2 (same generators, 80 replicates
each).  Places 0..4 counted from the word start, all pairs."""
import sys, os; sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["AGM_IMPORT_ONLY"] = "1"
import numpy as np
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "agm_word_or_segment2.py"), encoding="utf-8").read()
src = src.split("ev_real = build(")[0]          # take the helpers only
exec(src)
def pstat(X):
    out = np.zeros(5)
    for g in range(1, K + 1):
        a, b = X[:-g], X[g:]; m = (a == b) & (a != PAD)
        out += m[:, :5].sum(0)
    return out
def pexcess(X, nperm=60):
    r = pstat(X); acc = np.zeros(5)
    for _ in range(nperm):
        Z = X.copy()
        for ix in groups: Z[ix] = X[rng.permutation(ix)]
        acc += pstat(Z)
    return r - acc / nperm
Xr = build([c[first[i]:first[i] + L[i]] for i in np.flatnonzero(beta == 0)])
R = pexcess(Xr, 1000)
print("real excess by place 0..4: " + "  ".join(f"{v:+.1f}" for v in R))
for kind, f in (("W", 0.167), ("S", 0.264)):
    reps = np.array([pexcess(build(encipher(plaintext(kind), f))) for _ in range(80)])
    mu, sd = reps.mean(0), reps.std(0)
    print(f"{kind}: " + "  ".join(f"p{p}: {mu[p]:+.1f}±{sd[p]:.1f} (real z {(R[p]-mu[p])/sd[p]:+.2f})" for p in range(5)))
    sh = reps[:, 0] / np.maximum(reps.sum(1), 1)
    print(f"   share of the excess at place 0: replicates {sh.mean():.3f} ± {sh.std():.3f}; real {R[0]/R.sum():.3f}")
