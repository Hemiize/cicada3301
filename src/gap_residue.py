"""Gap 1 from the comparison with open-liber-primus.  A key stream that never takes one value
(primes mod 29 are never 0, primes - 1 never 28) forbids one plaintext for every cipher rune:
count(r) is about n (1 - P_English(r - e)) / 28 for c = p + k, or with P_English(e - r) for
c = k - p.  That survives skips, restarts, interrupters and the 'skip instead of a double' rule.
Directed test: T(e, sign) = sum_r count(r) (P(sign r - e) - 1/29), z against the multinomial
null, for all 29 e and both signs, whole text and per section.  Control: Emerson in runes
enciphered with primes and with primes - 1 (random start per section, retry rule q = 0.81),
and with a uniform key.  Read pages as a second control (their keys are known)."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK, agx_lib
N = 29
Ly = CK.layout(); c = Ly["c"].astype(int); n = len(c); sec = Ly["sec"]
rng = np.random.default_rng(5)
E = np.concatenate(agx_lib.english_tokens()[:40000]).astype(int) if isinstance(agx_lib.english_tokens(), list) else None
P = np.bincount(E, minlength=N) / len(E); Q = P - 1 / N; S = float((Q ** 2).sum())
print(f"English rune counts from {len(E)} runes; sum (P - 1/29)^2 = {S:.4f}; expected z for a never-zero stream on {n} runes: {-np.sqrt(n * S) * np.sqrt(N) / 28:+.2f}")


def zs(x):
    cnt = np.bincount(x, minlength=N).astype(float); m = len(x); out = np.zeros((2, N))
    for sg, s in enumerate((1, -1)):
        for e in range(N):
            q = Q[(s * np.arange(N) - e) % N]; out[sg, e] = (cnt * q).sum() / np.sqrt(m / N * (q ** 2).sum())
    return out


def report(name, x):
    z = zs(x); i = np.unravel_index(np.argmin(z), z.shape); j = np.unravel_index(np.argmax(z), z.shape)
    print(f"   {name:34s} n {len(x):6d}: most negative z {z[i]:+.2f} (sign {'+-'[i[0]]}, e {i[1]:2d}); most positive {z[j]:+.2f}; e = 0 plain {z[0, 0]:+.2f}, e = 1 plain {z[0, 1]:+.2f}, e = 28 plain {z[0, 28]:+.2f}")
    return z


print("REAL, unread sections (58 directions each; the smallest of 58 standard normals is about -2.3 +- 0.5)")
zr = report("sections 7-15 joined", c)
for s_ in np.unique(sec): report(f"section {s_}", c[sec == s_])
# controls
sieve = np.ones(400000, bool); sieve[:2] = False
for i in range(2, 633):
    if sieve[i]: sieve[i * i::i] = False
PR = np.flatnonzero(sieve)
secl = np.bincount(sec - sec.min())


def encipher(stream, q=0.81):
    out = []; t = 0
    for ln in secl:
        p = E[t:t + ln]; t += ln; k0 = int(rng.integers(0, 5000)); kk = stream[k0:k0 + 2 * ln + 50]; y = np.zeros(ln, int); u = 0
        for i in range(ln):
            v = (p[i] + kk[u]) % N
            if i and v == y[i - 1] and rng.random() < q:
                u += 1; v = (p[i] + kk[u]) % N
            y[i] = v; u += 1
        out.append(y)
    return np.concatenate(out)


print("CONTROLS (Emerson + Mabinogion runes, same section lengths, random start per section, retry rule)")
for nm, st in (("key = primes", PR % N), ("key = primes - 1", (PR - 1) % N), ("key = uniform 0..28", rng.integers(0, N, 400000))):
    y = encipher(st); report(nm, y); print(f"      doubles {int((y[1:] == y[:-1]).sum())}")
zz = []
for _ in range(300):
    zz.append(zs(rng.integers(0, N, n)).min())
zz = np.array(zz); print(f"random runes, 300 texts: most negative z {zz.mean():.2f} +- {zz.std():.2f}; share <= real ({zr.min():+.2f}): {np.mean(zz <= zr.min()):.3f}")
