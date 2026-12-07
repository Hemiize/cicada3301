"""Keys that obey a SPARSE linear recurrence modulo 29 (two taps, any lags up to 60):
     key[i] = a*key[i-r] + b*key[i-s] (+ d),  1 <= r < s <= 60, a, b = 1..28.
This is the family of lagged-Fibonacci generators and of every shift register with a three-term law;
recurrence_filter.py covered only lags up to 4.  If cipher = plain +- key, then
     t[i] = c[i] - a*c[i-r] - b*c[i-s]
depends on the plaintext alone (seed, constant and slips of the key drop out), so its counts are not flat.
Statistic: chi-square of the 29 counts of t, for all 1,770 lag pairs x 784 coefficient pairs.
Null: random texts with the doubles rule.  Control: Emerson in the real layout under such a key.
Usage: sparse_recurrence.py [text|null SEED|control SEED]   Output: sparse_recurrence_<tag>.txt"""
import sys, os, time
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cumsum_key as CK, agx_lib
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = 29; MAXLAG = 60
A = np.arange(1, N)

def scan(c, top=8, maxlag=MAXLAG):
    n = len(c); best = []; allmax = []
    ab = (np.arange(784) * N)[:, None]
    for s in range(2, maxlag + 1):
        X = c[s:]; Z = c[:n - s]; m = n - s
        bz = (A[:, None] * Z[None, :]) % N                           # 28 x m
        for r in range(1, s):
            Y = c[s - r:n - r]
            ay = (A[:, None] * Y[None, :]) % N                       # 28 x m
            T = (X[None, None, :] - ay[:, None, :] - bz[None, :, :]) % N      # a, b, m
            h = np.bincount((T.reshape(784, m) + ab).ravel(), minlength=784 * N).reshape(784, N)
            chi = ((h - m / N) ** 2).sum(1) / (m / N)
            k = int(chi.argmax()); allmax.append(chi[k]); best.append((float(chi[k]), r, s, k // 28 + 1, k % 28 + 1))
    best.sort(reverse=True)
    return best[:top], np.array(allmax)

def null_text(n, rng):
    x = rng.integers(0, N, n)
    for i in range(1, n):
        if x[i] == x[i - 1] and rng.random() < 0.81:
            x[i] = rng.integers(0, N)
    return x

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "text"; seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    out = open(os.path.join(ROOT, f"sparse_recurrence_{mode}{seed if mode != 'text' else ''}.txt"), "w", encoding="utf-8")
    def P(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); out.write(s + "\n"); out.flush()
    t0 = time.time(); Ly = CK.layout(); c = Ly["c"].astype(np.int64); n = len(c); rng = np.random.default_rng(100 + seed)
    if mode == "text":
        x = c; tag = "the text"
    elif mode == "null":
        x = null_text(n, rng); tag = f"random text {seed} with the doubles rule"
    else:
        tok = agx_lib.english_tokens(); w = Ly["w"]; wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]
        by = {}
        for t in tok: by.setdefault(len(t), []).append(t)
        p = np.zeros(n, np.int64)
        for t in range(len(L)):
            cand = by.get(int(L[t])) or by[max(k for k in by if k <= L[t])]
            p[first[t]:first[t] + L[t]] = np.resize(cand[rng.integers(len(cand))], L[t])
        s = int(rng.integers(6, MAXLAG + 1)); r = int(rng.integers(1, s)); a = int(rng.integers(1, N)); b = int(rng.integers(1, N)); d = int(rng.integers(0, N))
        key = list(rng.integers(0, N, s)); x = np.zeros(n, np.int64); prev = -1; skips = 0
        for i in range(n):
            while True:
                kk = (a * key[-r] + b * key[-s] + d) % N; key.append(kk); y = (p[i] + kk) % N
                if y == prev and rng.random() < 0.81:
                    skips += 1; continue
                break
            x[i] = y; prev = y
        tag = f"control {seed}: Emerson under key[i] = {a} key[i-{r}] + {b} key[i-{s}] + {d}, {skips} skips of the key"
    best, am = scan(x)
    P(f"{tag}: {len(am)} lag pairs x 784 coefficient pairs; largest chi-square per lag pair: mean {am.mean():.1f}, largest {am.max():.1f}  [{time.time() - t0:.0f}s]")
    P("   largest: " + "; ".join(f"{b[0]:.1f} (c[i] - {b[3]} c[i-{b[1]}] - {b[4]} c[i-{b[2]}])" for b in best))
