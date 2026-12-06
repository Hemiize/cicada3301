"""Slip-tolerant period test. If a periodic key is used and one key element is
skipped whenever a doubled cipher rune would appear (about 2.8 % of positions),
the repeat distance in the text is L - (number of skips in between), so the plain
kappa test is washed out for L above about 60. Here the coincidence z-scores of
lags L, L-1, L-2 ... are combined with Poisson weights (matched filter).
Control: English + random periodic key + skip rule, several periods."""
import sys, os, math
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
from fingerprint import english_corpus

N = 29
RATE = 0.028


def zcurve(secs, maxlag):
    z = np.zeros(maxlag + 200)
    for L in range(1, maxlag + 200):
        h = m = 0
        for s in secs:
            if len(s) > L:
                h += int((s[L:] == s[:-L]).sum()); m += len(s) - L
        e = m / N
        z[L] = (h - e) / math.sqrt(e * 28 / 29) if m > 50 else 0.0
    return z


def matched(z, maxlag, rate=RATE):
    out = np.zeros(maxlag + 1)
    for L in range(2, maxlag + 1):
        lam = rate * L
        smax = int(lam + 4 * math.sqrt(lam) + 3)
        w = np.array([math.exp(-lam + s * math.log(lam) - math.lgamma(s + 1)) for s in range(smax + 1)])
        w /= math.sqrt((w ** 2).sum())
        lo = max(1, L - smax)
        seg = z[lo:L + 1][::-1]
        out[L] = (w[:len(seg)] * seg).sum()
    return out


def encrypt(p, period, rng, skipprob=0.81):
    key = rng.integers(0, N, period)
    c, j = [], 0
    for x in p:
        v = (x + key[j % period]) % N
        while c and v == c[-1] and rng.random() < skipprob:
            j += 1
            v = (x + key[j % period]) % N
        c.append(v); j += 1
    return np.array(c)


if __name__ == "__main__":
    MAXLAG = 3000
    secs = [np.array(lp.idx(S[k])) for k in range(7, 16) if len(lp.idx(S[k])) > 100]
    lens = [len(s) for s in secs]
    z = zcurve(secs, MAXLAG); T = matched(z, MAXLAG)
    top = np.argsort(T)[::-1][:8]
    print("unsolved text: top matched-filter scores", [(int(L), round(float(T[L]), 2)) for L in top])
    rng = np.random.default_rng(11)
    eng = np.array(english_corpus(14000))
    null = []
    for _ in range(4):
        r = [rng.integers(0, N, n) for n in lens]
        null.append(matched(zcurve(r, MAXLAG), MAXLAG).max())
    print("random text, max score over all lags (4 runs):", [round(float(x), 2) for x in null])
    for period in (29, 61, 113, 251, 509, 1033):
        a = 0; sim = []
        for n in lens:
            sim.append(encrypt(eng[a:a + n], period, rng)); a += n
        zz = zcurve(sim, MAXLAG); TT = matched(zz, MAXLAG)
        best = int(TT.argmax())
        print(f"control period {period}: plain kappa z at the period {zz[period]:+.1f}, matched filter {TT[period]:+.1f} (max {TT.max():.1f} at lag {best})")
