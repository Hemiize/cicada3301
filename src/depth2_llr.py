"""Two stretches of one section under the same key up to a constant (k_(i+L) = k_i + v):
then D_i = c_(i+L) - c_i - v is the difference of two English texts.  Instead of only
counting how often D is 0 this computes the exact likelihood of the whole sequence D
under 'difference of two English bigram texts' (forward algorithm over the pair of
runes) against uniform noise.  Much more sensitive than the coincidence count.
For every section, lag L and constant v; the other lags are the null distribution.
Usage: depth2_llr.py sec [sec ...]"""
import sys, os, time
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
from fingerprint import english_corpus

N = 29
_corpus = english_corpus(60000)
_A = np.full((N, N), 0.5)
for _a, _b in zip(_corpus, _corpus[1:]):
    _A[_a, _b] += 1
A = _A / _A.sum(1, keepdims=True)
_u = np.bincount(_corpus, minlength=N) + 0.5
U = _u / _u.sum()
ar = np.arange(N)
LOGN = np.log(N)


def llr_all_v(D):
    """D: (n,) values mod 29.  Returns (29,) log-likelihood ratios for D - v, v = 0..28."""
    n = len(D)
    Dv = (D[None, :] - ar[:, None]) % N                       # (v, n)
    b0 = (ar[None, :] - Dv[:, 0][:, None]) % N                # (v, a): b = a - D
    alpha = U[None, :] * U[b0]
    s = alpha.sum(1); ll = np.log(s); alpha /= s[:, None]
    rows = b0
    for i in range(1, n):
        cols = (ar[None, :] - Dv[:, i][:, None]) % N          # (v, a')
        B = A[rows[:, :, None], cols[:, None, :]]             # (v, a, a')
        alpha = np.einsum("va,ab,vab->vb", alpha, A, B)
        s = alpha.sum(1); ll += np.log(s); alpha /= s[:, None]
        rows = cols
    return ll + n * LOGN


if __name__ == "__main__":
    t0 = time.time()
    rng = np.random.default_rng(3)
    # control: two English texts of 324 runes, same random key, constant 1
    e1 = np.array(english_corpus(20000)[3000:3324]); e2 = np.array(english_corpus(20000)[9000:9324])
    k = rng.integers(0, N, 324)
    c1 = (e1 + k) % N; c2 = (e2 + k + 1) % N
    r = llr_all_v((c2 - c1) % N)
    print("control (2 x 324 English runes, key difference 1): LLR by v:", np.round(r, 1).tolist(), "-> best v", int(r.argmax()))
    r = llr_all_v(rng.integers(0, N, 324)); print("random 324: max over v %.1f, mean %.1f" % (r.max(), r.mean())); sys.stdout.flush()
    for k in [int(x) for x in sys.argv[1:]]:
        c = np.array(lp.idx(S[k])); n = len(c)
        res = []
        for L in range(2, n - 150):
            for sign, name in ((1, "c2-c1"),):
                r = llr_all_v((c[L:] - c[:-L]) % N)
                v = int(r.argmax()); res.append((float(r[v]), L, v, n - L))
            if L % 200 == 0:
                print(f"  sec {k}: lag {L}, best so far {max(res)[:3]}  [{time.time() - t0:.0f}s]"); sys.stdout.flush()
        res.sort(reverse=True)
        arr = np.array([x[0] for x in res])
        print(f"sec {k}: {len(res)} lags; LLR (best v per lag): median {np.median(arr):.1f}, 99 % {np.quantile(arr, 0.99):.1f}; top: " +
              "; ".join(f"{x[0]:.1f} L={x[1]} v={x[2]} n={x[3]}" for x in res[:8]))
        for L0 in (241, 880, 1265):
            for x in res:
                if x[1] == L0:
                    print(f"     lag {L0}: LLR {x[0]:.1f} v={x[2]} n={x[3]}, rank {res.index(x) + 1} of {len(res)}")
        sys.stdout.flush()
