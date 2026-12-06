"""Does the cipher-difference histogram contain a small admixture of the English
plaintext-difference distribution?  obs(d) = (1-lam) * uniform + lam * q(d).
Tested for the difference at lags 1..6, and for sums; lam with a bootstrap error."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
from fingerprint import english_corpus

N = 29
eng = np.array(english_corpus(60000))
C = [np.array(lp.idx(S[k])) for k in range(7, 16)]
rng = np.random.default_rng(3)


def hist(arrs, lag, sign):
    h = np.zeros(N)
    for c in arrs:
        d = (c[lag:] + sign * c[:-lag]) % N
        h += np.bincount(d, minlength=N)
    return h


def fit(obs, q, skip0):
    idx = np.arange(1, N) if skip0 else np.arange(N)
    o = obs[idx] / obs[idx].sum()
    qq = q[idx] / q[idx].sum()
    u = 1.0 / len(idx)
    x = qq - u
    lam = float((x * (o - u)).sum() / (x * x).sum())
    # error: multinomial sampling of a uniform histogram
    n = int(obs[idx].sum())
    sims = rng.multinomial(n, np.full(len(idx), u), size=3000) / n
    sd = float(((sims - u) @ x / (x * x).sum()).std())
    return lam, sd


for name, sign in (("difference c_i - c_(i-L)", -1), ("sum c_i + c_(i-L)", 1)):
    print(name)
    for lag in range(1, 7):
        obs = hist(C, lag, sign)
        q = hist([eng], lag, sign)
        chi = ((obs[1:] - obs[1:].mean()) ** 2 / obs[1:].mean()).sum()
        lam, sd = fit(obs, q, skip0=(sign == -1 and lag == 1))
        lam0, sd0 = fit(obs, q, skip0=True)
        print(f"  lag {lag}: chi2 of non-zero values {chi:5.1f} (27 df); share of English-like positions {lam:+.4f} +- {sd:.4f}  (zero excluded: {lam0:+.4f} +- {sd0:.4f})")
# which differences deviate at lag 1
obs = hist(C, 1, -1)
m = obs[1:].mean()
print("\nlag-1 difference counts, d = 1..28, as z-scores:")
print(" ".join(f"{(o - m) / m ** .5:+.1f}" for o in obs[1:]))
q = hist([eng], 1, -1); q = q / q.sum()
print("English difference probabilities x 29:")
print(" ".join(f"{v * 29:.2f}" for v in q[1:]))
