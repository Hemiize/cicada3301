"""The 28-step chain: c_i = c_(i-1) + 1 + x_i (mod 29), x_i in 0..27, and a repeated cipher rune
standing for the one plaintext rune that has no room (EA, the 29th rune; 0.68 % in English, the
doubles are 0.66 %).  Then x = step - 1 is the real cipher symbol, on 28 values.
Key-free and simple-key tests in that domain (index of coincidence x 28; flat = 1.00, English 1.7):
  1. x itself
  2. x_i - x_(i-g) and x_i + x_(i-g) mod 28, g = 1..60        (autokeys on x)
  3. x_i - c_(i-g) and x_i + c_(i-g) mod 28 for cipher runes c, g = 1..30    (cipher rune as key)
  4. columns of every period 1..1500                             (repeating key mod 28)
  5. x_i - a*i mod 28 is covered by 4; x_i - t(i) for running totals of x (sum of all earlier x)
Doubles are kept in place as gaps (they use a key place) and, as a variant, removed."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from solved import S
rng = np.random.default_rng(3)
N = 29; M = 28
secs = [np.array(lp.idx(S[k])) for k in range(7, 16)]


def ioc(v, m=M):
    h = np.bincount(v, minlength=m).astype(float); n = h.sum()
    return (h * (h - 1)).sum() / (n * (n - 1)) * m


def zscore(v, m=M):
    n = len(v); return (ioc(v, m) - 1) / np.sqrt(2 * (m - 1) / (n * n)) / 1.0 if n > 50 else 0.0


rows = []
for variant in ("doubles kept as gaps", "doubles removed"):
    X = []; C = []; OK = []
    for r in secs:
        d = (r[1:] - r[:-1]) % N
        if variant == "doubles removed":
            keep = d > 0; X.append(d[keep] - 1); C.append(r[1:][keep]); OK.append(np.ones(keep.sum(), bool))
        else:
            X.append(np.where(d > 0, d - 1, 0)); C.append(r[1:]); OK.append(d > 0)
        X.append(np.array([0])); C.append(np.array([0])); OK.append(np.array([False]))      # section boundary
    x = np.concatenate(X); c = np.concatenate(C); ok = np.concatenate(OK)
    print(f"--- {variant}: {ok.sum()} symbols")
    print(f"1. x itself: IoC x 28 = {ioc(x[ok]):.4f} (z {zscore(x[ok]):+.2f})")
    best = []
    for g in range(1, 61):
        m = ok[g:] & ok[:-g]
        for nm, v in ((f"x_i - x_(i-{g})", (x[g:] - x[:-g]) % M), (f"x_i + x_(i-{g})", (x[g:] + x[:-g]) % M)):
            best.append((zscore(v[m]), nm, ioc(v[m])))
    best.sort(reverse=True); print("2. autokeys on x, largest z: " + "; ".join(f"{nm} {i:.3f} (z {z:+.2f})" for z, nm, i in best[:3]) + f"; of {len(best)}")
    best = []
    for g in range(1, 31):
        m = ok[g:]
        for nm, v in ((f"x_i - c_(i-{g})", (x[g:] - c[:-g]) % M), (f"x_i + c_(i-{g})", (x[g:] + c[:-g]) % M), (f"x_i - c_(i-{g}) mod 29", (x[g:] - c[:-g]) % N), (f"x_i + c_(i-{g}) mod 29", (x[g:] + c[:-g]) % N)):
            mm = 29 if nm.endswith("mod 29") else M
            best.append((zscore(v[m], mm), nm, ioc(v[m], mm)))
    best.sort(reverse=True); print("3. cipher rune as key, largest z: " + "; ".join(f"{nm} {i:.3f} (z {z:+.2f})" for z, nm, i in best[:3]) + f"; of {len(best)}")
    best = []; xs = x[ok]; n = len(xs)
    for p in range(1, 1501):
        tot = 0.0; pairs = 0.0
        idx = np.arange(len(x))[ok] % p if variant != "doubles removed" else np.arange(n) % p
        t = np.bincount(idx * M + xs, minlength=p * M).reshape(p, M).astype(float); row = t.sum(1)
        co = (t * (t - 1)).sum(); pr = (row * (row - 1)).sum()
        if pr > 0:
            k = co / pr * M; best.append(((k - 1) / np.sqrt(2 * (M - 1) / pr), p, k))
    best.sort(reverse=True); print("4. repeating key mod 28, periods 1-1500, largest z: " + "; ".join(f"period {p} {k:.3f} (z {z:+.2f})" for z, p, k in best[:4]))
    tsum = np.cumsum(np.where(ok, x, 0)); v = (x[1:] - tsum[:-1]) % M; v2 = (x[1:] + tsum[:-1]) % M
    print(f"5. running total of x as key: IoC {ioc(v[ok[1:]]):.3f} (z {zscore(v[ok[1:]]):+.2f}), with + {ioc(v2[ok[1:]]):.3f} (z {zscore(v2[ok[1:]]):+.2f})")
# control: English (28 runes, EA as repeat) under a repeating key of length 37 through the chain
from fingerprint import prose_corpus
eng = np.array(prose_corpus("runes", "train")[:12956]); key = rng.integers(0, M, 37); cc = [int(rng.integers(0, N))]
for i, p in enumerate(eng):
    cc.append(cc[-1] if p == 28 else (cc[-1] + 1 + (p + key[i % 37]) % M) % N)
cc = np.array(cc); d = (cc[1:] - cc[:-1]) % N; okc = d > 0; xc = np.where(okc, d - 1, 0)
idx = np.arange(len(xc))[okc] % 37; t = np.bincount(idx * M + xc[okc], minlength=37 * M).reshape(37, M).astype(float); row = t.sum(1)
k = (t * (t - 1)).sum() / (row * (row - 1)).sum() * M
print(f"control: English through the chain with a 37-long key: doubles {100 * (~okc).mean():.2f} %, rune counts chi-square {(((np.bincount(cc, minlength=N) - len(cc) / N) ** 2) / (len(cc) / N)).sum():.0f} on 28, column IoC at period 37: {k:.3f}")
