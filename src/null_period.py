"""Periodic key hidden by null runes.
Model: chain cipher (step between consecutive real runes = F(plaintext rune, key element)),
key of period P counted in REAL runes, plus about 10 % random nulls.  Two steps share a key
element when the number of real runes between them is a multiple of P; with nulls that is
a cipher distance of k*P + (number of nulls in between), a blurred peak.  Matched filter:
T(P) = sum over k and lags L of w(L | k*P) * z(L), w = negative-binomial probability of
L - k*P nulls, z(L) = coincidence z-score of the stream at lag L.
Streams: cipher differences (chain cipher) and cipher runes (ordinary Vigenere with nulls).
Usage: null_period.py [nsim]"""
import sys, os
import numpy as np
from math import lgamma, log, exp
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
from fingerprint import english_corpus
N = 29; Q = 0.095; LMAX = 700; PMAX = 300
INV = np.array([0] + [pow(x, 27, N) for x in range(1, N)])


def zlags(parts):
    """parts: list of arrays (sections). Returns z(L) for L = 1..LMAX, pooled over the parts."""
    z = np.zeros(LMAX + 1)
    f = np.bincount(np.concatenate(parts), minlength=N).astype(np.float64); f /= f.sum()
    kap = float((f * f).sum())                       # chance level from the stream's own histogram
    for L in range(1, LMAX + 1):
        m = 0; n = 0
        for x in parts:
            if len(x) > L:
                m += int((x[L:] == x[:-L]).sum()); n += len(x) - L
        e = n * kap
        z[L] = (m - e) / np.sqrt(e * (1 - kap)) if n > 50 else 0.0
    return z


def weights():
    W = {}
    for P in range(2, PMAX + 1):
        w = np.zeros(LMAX + 1)
        k = 1
        while k * P <= LMAX - 5:
            r = k * P
            for j in range(0, LMAX - r + 1):
                lw = lgamma(r + j) - lgamma(j + 1) - lgamma(r) + j * log(Q) + r * log(1 - Q)
                if lw > -12:
                    w[r + j] += exp(lw)
            k += 1
        W[P] = w / np.sqrt((w * w).sum())
    return W


W = weights()


def best(parts):
    z = zlags(parts)
    z[1] = 0.0                                   # the doubles signature itself
    T = {P: float(W[P] @ z) for P in W}
    P = max(T, key=T.get)
    return T[P], P, T


def streams(secs):
    return {"runes": secs, "differences": [(c[1:] - c[:-1]) % N for c in secs]}


def chain_sim(P, rng, mode, lens):
    out = []
    eng = np.array([x for x in english_corpus(60000) if x < 28])
    pos = 0
    key = rng.integers(1, N, P)
    for n in lens:
        c = [int(rng.integers(0, N))]; real = c[0]; j = 0
        while len(c) < n:
            if rng.random() < Q:
                c.append(int(rng.integers(0, N))); continue
            p = int(eng[pos % len(eng)]); pos += 1
            k = int(key[j % P]); j += 1
            if mode == "mult":
                real = (real + (p + 1) * k) % N
            elif mode == "add":
                d = (p + k) % N
                real = (real + d) % N
            else:                                   # plain Vigenere on runes with nulls
                real = (p + k) % N
            c.append(real)
        out.append(np.array(c[:n]))
    return out


def fake(lens, rng):
    out = []
    for n in lens:
        c = rng.integers(0, N, n)
        for i in range(1, n):
            if c[i] == c[i - 1] and rng.random() < 0.81:
                c[i] = (c[i] + rng.integers(1, N)) % N
        out.append(c)
    return out


if __name__ == "__main__":
    nsim = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    rng = np.random.default_rng(12)
    secs = [np.array(lp.idx(S[k])) for k in (7, 8, 9, 11, 12, 13, 14, 15)]
    lens = [len(c) for c in secs]
    for mode, P in (("mult", 7), ("mult", 13), ("mult", 29), ("mult", 61), ("mult", 113), ("mult", 211), ("add", 13), ("add", 61), ("vig", 13), ("vig", 61), ("vig", 113)):
        sim = chain_sim(P, rng, mode, lens)
        r = {nm: best(x)[:2] for nm, x in streams(sim).items()}
        print(f"control {mode} period {P}: " + "; ".join(f"{nm} T = {t:.1f} at P = {p}" for nm, (t, p) in r.items())); sys.stdout.flush()
    for nm, x in streams(secs).items():
        t, p, T = best(x)
        top = sorted(T.items(), key=lambda kv: -kv[1])[:6]
        print(f"REAL {nm}: largest T = {t:.2f} at P = {p}; next: " + ", ".join(f"{pp}: {tt:.2f}" for pp, tt in top[1:])); sys.stdout.flush()
    mx = {"runes": [], "differences": []}
    for s in range(nsim):
        for nm, x in streams(fake(lens, rng)).items():
            mx[nm].append(best(x)[0])
    for nm in mx:
        a = np.array(mx[nm]); print(f"random text ({nsim} sims) {nm}: largest T median {np.median(a):.2f}, max {a.max():.2f}")
