"""The multiplicative form of the 28-step chain.
With the runes numbered 1..29, EA is 29 = 0 (mod 29).  A cipher  step_i = c_i - c_(i-1) = n(p_i) * k_i
(mod 29) with a key that is never 0 gives a repeated cipher rune exactly where the plaintext has EA
(0.67 % of the solved pages, 87 +- 9 expected in 12,956 runes, 86 found), and flat counts otherwise.
Through the discrete logarithm (2 is a primitive root of 29) this is an additive cipher mod 28:
y_i = dlog(step_i) = dlog n(p_i) + dlog k_i.
Tests without a key guess:
  1. pair tables, any substitution:  (c_(i-g), step_i)  and  (step_(i-g), step_i), g = 1..60.
     A step that depends on an earlier cipher rune or an earlier step in ANY way shows here.
  2. plaintext autokeys, solved without the seed:  y_i = a_i + a_(i-g)  or  a_i - a_(i-g).
     Then the alternating (or plain) partial sums of y along every chain i, i+g, i+2g... are the
     plaintext symbols shifted by a constant per chain (and per parity).  Index of coincidence inside
     those classes; chains restart at every double.  Domains: runes mod 29, steps mod 29,
     step - 1 mod 28, dlog step mod 28.
  3. the same with one more feedback: y_i = a_i + y_(i-g) is the plain difference test (chain28_test)."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from solved import S
rng = np.random.default_rng(5)
N = 29
DLOG = np.zeros(N, dtype=np.int64); v = 1
for e in range(28):
    DLOG[v] = e; v = v * 2 % N
secs = [np.array(lp.idx(S[k]), dtype=np.int64) for k in range(7, 16)]


def chi_z(a, b, na, nb):
    t = np.bincount(a * nb + b, minlength=na * nb).reshape(na, nb).astype(float)
    t = t[t.sum(1) > 0][:, t.sum(0) > 0]; n = t.sum(); ex = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / n
    x = ((t - ex) ** 2 / ex).sum(); df = (t.shape[0] - 1) * (t.shape[1] - 1)
    return (x - df) / np.sqrt(2 * df)


def pair_tables(texts, gmax=60):
    out = []
    for g in range(1, gmax + 1):
        A = []; B = []; C = []; D = []
        for r in texts:
            st = (r[1:] - r[:-1]) % N                      # st[j] = step into rune j+1
            if len(st) <= g + 1:
                continue
            # (c_(i-g), step_i): rune index i-g, step index i-1
            i = np.arange(g, len(r)); c0 = r[i - g]; s1 = st[i - 1]; m = s1 > 0
            A.append(c0[m]); B.append(s1[m])
            j = np.arange(g, len(st)); s0 = st[j - g]; s2 = st[j]; m2 = (s0 > 0) & (s2 > 0)
            C.append(s0[m2]); D.append(s2[m2])
        out.append((chi_z(np.concatenate(A), np.concatenate(B), N, N), f"(c_(i-{g}), step_i)"))
        out.append((chi_z(np.concatenate(C), np.concatenate(D), N, N), f"(step_(i-{g}), step_i)"))
    return out


def class_ioc(runs, g, sign, M):
    """runs: list of symbol arrays (unbroken stretches).  Partial sums along chains of lag g:
    a_i = y_i - sign * a_(i-g) with a = 0 before the start; classes = (run, chain, parity if sign = +1).
    returns (coincidences, pairs)"""
    co = 0.0; pr = 0.0
    for y in runs:
        n = len(y)
        if n < 4 * g + 4:
            continue
        for c in range(g):
            col = y[c::g]
            if sign > 0:                                    # y = a_i + a_(i-g): alternating sums
                alt = np.cumsum(col * np.where(np.arange(len(col)) % 2 == 0, 1, -1))
                a = alt * np.where(np.arange(len(col)) % 2 == 0, 1, -1)
                parts = (a[0::2] % M, a[1::2] % M)
            else:                                           # y = a_i - a_(i-g): plain sums
                parts = (np.cumsum(col) % M,)
            for p in parts:
                h = np.bincount(p, minlength=M).astype(float); m = h.sum()
                co += (h * (h - 1)).sum(); pr += m * (m - 1)
    return co, pr


def autokey_scan(name, runs, M, gmax=40):
    rows = []
    for g in range(1, gmax + 1):
        for sign, nm in ((1, "a_i + a_(i-g)"), (-1, "a_i - a_(i-g)")):
            co, pr = class_ioc(runs, g, sign, M)
            if pr > 0:
                k = co / pr * M; rows.append(((k - 1) / np.sqrt(2 * (M - 1) / pr), g, nm, k))
    rows.sort(reverse=True)
    z = np.array([r[0] for r in rows])
    print(f"   {name}: {len(rows)} tests, mean z {z.mean():+.2f}, sd {z.std():.2f}; largest: " + "; ".join(f"{nm}, g = {g}: IoC x {M} = {k:.3f} (z {zz:+.2f})" for zz, g, nm, k in rows[:3]))


def domains(texts):
    """name, modulus, list of unbroken runs"""
    out = [("runes mod 29", N, list(texts))]
    st = [(r[1:] - r[:-1]) % N for r in texts]
    out.append(("steps mod 29 (doubles kept as 0)", N, st))
    r28 = []; rdl = []
    for s in st:
        cuts = np.flatnonzero(s == 0); a = 0
        for b in list(cuts) + [len(s)]:
            if b - a > 0:
                r28.append(s[a:b] - 1); rdl.append(DLOG[s[a:b]])
            a = b + 1
    out.append(("step - 1 mod 28 (runs between doubles)", 28, r28)); out.append(("dlog of step mod 28 (runs between doubles)", 28, rdl))
    return out


if __name__ == "__main__":
    print(f"sections 7-15: {sum(len(r) for r in secs)} runes")
    print("1. pair tables against independence (z of the chi-square, 28 x 28 or 29 x 28 cells)")
    res = pair_tables(secs); z = np.array([a for a, b in res]); res.sort(reverse=True)
    print(f"   {len(res)} tables, mean z {z.mean():+.2f}, sd {z.std():.2f}; largest: " + "; ".join(f"{b} {a:+.2f}" for a, b in res[:5]))
    print(f"   lag 1: " + "; ".join(f"{b} {a:+.2f}" for a, b in res if "-1)" in b))
    print("2. plaintext autokeys solved without the seed (flat = 1.00)")
    for nm, M, runs in domains(secs):
        autokey_scan(nm, runs, M)
    # controls
    from fingerprint import prose_corpus
    eng = np.array(prose_corpus("runes", "train")[:12956]); num = (eng + 1) % N           # 1..28, EA = 0
    print("controls (English, 12,956 runes):")
    # (a) step = n(p_i) * n(p_(i-3)) mod 29  -> dlog domain: a_i + a_(i-3); a double where either is EA
    c = [int(rng.integers(0, N))]
    for i in range(len(num)):
        k = num[i - 3] if i >= 3 else 5
        c.append((c[-1] + num[i] * k) % N)
    c = np.array(c); print(f"   (a) step = n(p_i) * n(p_(i-3)): doubles {100 * (c[1:] == c[:-1]).mean():.2f} %")
    for nm, M, runs in domains([c]):
        if "dlog" in nm:
            autokey_scan(nm, runs, M)
    r = pair_tables([c], 6); r.sort(reverse=True); print("       pair tables, largest: " + "; ".join(f"{b} {a:+.2f}" for a, b in r[:3]))
    # (b) step = n(p_i) * (c_(i-2) + 1 or 1) : cipher rune as key
    c = [int(rng.integers(0, N)), int(rng.integers(0, N))]
    for i in range(len(num)):
        k = (c[-2] + 1) % N or 1
        c.append((c[-1] + num[i] * k) % N)
    c = np.array(c); r = pair_tables([c], 6); r.sort(reverse=True)
    print(f"   (b) step = n(p_i) * n(c_(i-2)): doubles {100 * (c[1:] == c[:-1]).mean():.2f} %; pair tables, largest: " + "; ".join(f"{b} {a:+.2f}" for a, b in r[:3]))
    # (c) plain autokey on runes c_i = p_i + p_(i-7)
    c = np.array([(eng[i] + (eng[i - 7] if i >= 7 else 3)) % N for i in range(len(eng))])
    for nm, M, runs in domains([c]):
        if nm.startswith("runes"):
            autokey_scan(nm, runs, M)
