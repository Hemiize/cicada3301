"""Tests on derived streams of the unsolved ciphertext: first difference
d_i = c_i - c_(i-1), second difference, ratio c_i / c_(i-1), sum c_i + c_(i-1).
For each: symbol distribution, IoC, kappa (coincidences at lag L) for L up to 3000.
A ciphertext-autokey scheme c_i = c_(i-1) + E_i(p_i) with a periodic or reused
E would show up in the difference stream but not in c itself."""
import sys, os, math
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S

N = 29
INV = [0] + [pow(a, -1, N) for a in range(1, N)]
secs = [np.array(lp.idx(S[k])) for k in range(7, 16) if len(lp.idx(S[k])) > 50]


def derive(c, kind):
    a, b = c[:-1], c[1:]
    if kind == "diff":
        return (b - a) % N
    if kind == "diff2":
        d = (b - a) % N
        return (d[1:] - d[:-1]) % N
    if kind == "sum":
        return (b + a) % N
    if kind == "ratio":
        m = a != 0
        return np.where(m, (b * np.array(INV)[a]) % N, -1)
    if kind == "lag2diff":
        return (c[2:] - c[:-2]) % N


def kappa(streams, maxlag):
    out = []
    for L in range(1, maxlag + 1):
        h = m = 0
        for s in streams:
            if len(s) > L:
                x, y = s[L:], s[:-L]
                ok = (x >= 0) & (y >= 0)
                h += int((x[ok] == y[ok]).sum()); m += int(ok.sum())
        out.append((h, m))
    return out


rng = np.random.default_rng(5)
for kind in ("diff", "diff2", "sum", "ratio", "lag2diff"):
    st = [derive(c, kind) for c in secs]
    allv = np.concatenate(st); allv = allv[allv >= 0]
    cnt = np.bincount(allv, minlength=N)
    n = len(allv)
    ioc = (cnt * (cnt - 1)).sum() / (n * (n - 1)) * N
    nz = cnt[1:] if kind in ("diff",) else cnt
    chi = ((nz - nz.mean()) ** 2 / nz.mean()).sum()
    p0 = cnt[0] / n
    k = kappa(st, 3000)
    pexp = (cnt / n) @ (cnt / n)
    zs = sorted((((h - m * pexp) / math.sqrt(m * pexp * (1 - pexp))), L + 1, h) for L, (h, m) in enumerate(k))
    print(f"{kind:9s} n={n} IoC={ioc:.4f} zero-rate={p0*100:.2f}% chi2(nonzero uniform, df={len(nz)-1})={chi:.1f}")
    print(f"   kappa lags 1..3000: top {[(round(z,1), L) for z, L, h in zs[-5:][::-1]]}  bottom {[(round(z,1), L) for z, L, h in zs[:3]]}  (chance max about +-{math.sqrt(2*math.log(3000)):.1f})")
# control: synthetic ciphertext-autokey with period-37 key on English
from fingerprint import english_corpus
eng = np.array(english_corpus(13000)[:12900])
key = rng.integers(0, N, 37)
c = np.zeros(len(eng), dtype=np.int64)
for i in range(1, len(eng)):
    c[i] = (c[i - 1] + eng[i] + key[i % 37]) % N
d = derive(c, "diff")
k = kappa([d], 200)
cnt = np.bincount(d, minlength=N); pexp = (cnt / len(d)) @ (cnt / len(d))
zs = sorted((((h - m * pexp) / math.sqrt(m * pexp * (1 - pexp))), L + 1) for L, (h, m) in enumerate(k))
print("control (cipher-autokey, period 37): top kappa lags of diff stream", [(round(z, 1), L) for z, L in zs[-4:][::-1]])
