"""Linear ciphertext feedback of order up to 3 with arbitrary coefficients:
   p_i = s_i + a1 s_(i-1) + a2 s_(i-2) + a3 s_(i-3)   (mod M),  all a1, a2, a3
in four domains s: runes (mod 29), steps (mod 29), step - 1 (mod 28), dlog step (mod 28).
Covers running sums of the plaintext of any order (differences of the cipher), cipher autokeys
with multipliers, and their mixtures.  Statistic: index of coincidence of p (flat = 1)."""
import sys, os, time
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from solved import S
from fingerprint import prose_corpus
N = 29
DLOG = np.zeros(N, dtype=np.int64); v = 1
for e in range(28):
    DLOG[v] = e; v = v * 2 % N


def domains(texts):
    R = []; ST = []; X = []; Y = []; OKR = []; OKS = []
    for r in texts:
        st = (r[1:] - r[:-1]) % N; z = st == 0
        R.append(r); OKR.append(np.arange(len(r)) >= 3)
        ST.append(st); OKS.append(np.arange(len(st)) >= 3)
        bad = z.copy()
        for g in (1, 2, 3):
            bad[g:] |= z[:-g]
        ok28 = (~bad) & (np.arange(len(st)) >= 3)
        X.append(np.where(z, 0, st - 1)); Y.append(DLOG[st]); OKS28 = ok28
        OKR[-1] = OKR[-1]; OKS[-1] = OKS[-1]; X[-1] = (X[-1], ok28); Y[-1] = (Y[-1], ok28)
    cat = np.concatenate
    return [("runes mod 29", N, cat(R), cat(OKR)), ("steps mod 29", N, cat(ST), cat(OKS)),
            ("step - 1 mod 28", 28, cat([a for a, b in X]), cat([b for a, b in X])), ("dlog step mod 28", 28, cat([a for a, b in Y]), cat([b for a, b in Y]))]


def scan(name, M, s, ok, show=True):
    n = len(s); idx = np.flatnonzero(ok); idx = idx[idx >= 3]
    s0 = s[idx]; s1 = s[idx - 1]; s2 = s[idx - 2]; s3 = s[idx - 3]; m = len(idx)
    sd = np.sqrt(2 * (M - 1)) / m; best = []
    a3 = np.arange(M)
    for a1 in range(M):
        for a2 in range(M):
            base = (s0 + a1 * s1 + a2 * s2) % M
            p = (base[None, :] + a3[:, None] * s3[None, :]) % M
            h = np.zeros((M, M)); 
            for t in range(M):
                h[t] = np.bincount(p[t], minlength=M)
            k = (h * (h - 1)).sum(1) / (m * (m - 1)) * M
            j = int(k.argmax()); best.append(((k[j] - 1) / sd, a1, a2, j, k[j]))
    best.sort(reverse=True); z = np.array([b[0] for b in best])
    if show:
        print(f"   {name}: {M ** 3} coefficient triples on {m} places; largest IoC x {M}: " + "; ".join(f"a = ({a1}, {a2}, {a3_}): {k:.3f} (z {zz:+.1f})" for zz, a1, a2, a3_, k in best[:4]))
    return best


if __name__ == "__main__":
    t0 = time.time(); rng = np.random.default_rng(8)
    secs = [np.array(lp.idx(S[k]), dtype=np.int64) for k in range(7, 16)]
    print("sections 7-15 (the missing doubles alone give z up to about 6-12 for patterns that contain s_i - s_(i-1) on the runes; a real feedback gives hundreds):")
    for nm, M, s, ok in domains(secs):
        scan(nm, M, s, ok)
    print(f"[{int(time.time() - t0)}s]")
    eng = np.array(prose_corpus("runes", "train")[:12956])
    # control: c_i = p_i + 3 c_(i-1) + 7 c_(i-3)
    c = [1, 2, 3]
    for p in eng:
        c.append((p + 3 * c[-1] + 7 * c[-3]) % N)
    c = np.array(c); b = scan("control c_i = p_i + 3 c_(i-1) + 7 c_(i-3), runes", N, c, np.ones(len(c), bool), False)[0]
    print(f"control: found a = ({b[1]}, {b[2]}, {b[3]}), IoC x 29 = {b[4]:.3f} (z {b[0]:+.0f}); expected (26, 0, 22)")
    # control: double running sum of the plaintext
    c = np.cumsum(np.cumsum(eng) % N) % N; b = scan("x", N, c, np.ones(len(c), bool), False)[0]
    print(f"control, double running sum of the plaintext: found a = ({b[1]}, {b[2]}, {b[3]}), IoC x 29 = {b[4]:.3f} (z {b[0]:+.0f}); expected (27, 1, 0)")
