"""Both in-word regularities are linear (c_i = c_(i-5); c_i = 24 - 2 c_(i-6)).  Scan of all laws
with three runes of a word: c_i = a c_(i-d1) + b c_(i-d2) + g mod 29, a and b not zero,
1 <= d1 < d2 <= 8: 28 lag pairs x 28 x 28 x 29 laws.  z against the flat chance; the largest is
compared with texts whose runes are shuffled inside each word (150 texts)."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
N = 29
Ly = CK.layout(); c = Ly["c"].astype(int); n = len(c); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L)
rng = np.random.default_rng(8)
PAIRS = [(d1, d2) for d2 in range(2, 9) for d1 in range(1, d2)]
IDX = {d: (lambda i: i[wi[i] == wi[i - d]])(np.arange(d, n)) for d in range(1, 9)}
Bv = np.arange(1, N)[:, None]; OFF = (np.arange(N - 1) * N)[:, None]


def scan(cc, top=0):
    best = (-9, None); allz = []
    for d1, d2 in PAIRS:
        i = IDX[d2]; y = cc[i]; x1 = cc[i - d1]; x2 = cc[i - d2]; tot = len(i); e = tot / N; sd = np.sqrt(e * 28 / 29)
        for a in range(1, N):
            u = (y - a * x1) % N; v = (u[None, :] - Bv * x2[None, :]) % N
            S = np.bincount((v + OFF).ravel(), minlength=(N - 1) * N).reshape(N - 1, N); z = (S - e) / sd
            k = np.unravel_index(np.argmax(z), z.shape)
            if z[k] > best[0]: best = (z[k], (d1, d2, a, k[0] + 1, k[1], int(S[k]), tot))
            if top: allz.append((z[k], d1, d2, a, k[0] + 1, k[1], int(S[k]), tot))
    return best, sorted(allz, reverse=True)[:top]


real, tops = scan(c, 8)
print(f"laws tested: {len(PAIRS) * 28 * 28 * 29:,}")
print("largest in the real text:")
for z, d1, d2, a, b, g, s, tot in tops: print(f"   c_i = {a} c_(i-{d1}) + {b} c_(i-{d2}) + {g}: {s} of {tot} (chance {tot / N:.1f}), z {z:+.2f}")
nul = []
for t in range(150):
    cc = c.copy()
    for q in range(nw): cc[first[q]:first[q] + L[q]] = rng.permutation(c[first[q]:first[q] + L[q]])
    nul.append(scan(cc)[0][0])
    if t % 25 == 24: print(f"   ... {t + 1} null texts, largest z so far {np.mean(nul):.2f} +- {np.std(nul):.2f}", flush=True)
nul = np.array(nul); print(f"null: largest z {nul.mean():.2f} +- {nul.std():.2f}, max {nul.max():.2f}; share >= real {np.mean(nul >= real[0]):.3f}")
