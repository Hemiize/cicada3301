"""Wheatstone-type clock cipher: two hands on rings of different size move together.  The
plaintext hand always moves forward to the next letter (1..M steps on a ring of M places, the
blank between words may be a place), the cipher hand makes the same number of steps on its ring
of 29.  Such a cipher never repeats a rune except for one special plaintext step, and its counts
are flat.  Decipherment needs no key except the order of the outer ring: the place of the
plaintext letter is the running total of the cipher steps mod M, so that total would be the
plaintext under ONE substitution (IoC far above flat).
Test: steps s_i = c_i - c_(i-1) mod 29 written as 1..29 (0 -> 29) or 0..28 or 1..28 + repeat = 30,
totals mod M for M = 2..120, through the text, per section, per sentence and per word; also the
inverse arrangement (cipher ring larger: totals of steps taken mod M then reduced).  Control:
Emerson through a clock with outer ring 30 (29 runes + blank) in random order."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK, agx_lib
N = 29
Ly = CK.layout(); c = Ly["c"].astype(int); n = len(c); w = Ly["w"]; sec = Ly["sec"]; cl = Ly["cl"]
rng = np.random.default_rng(4)


def ioc(x, M):
    cnt = np.bincount(x, minlength=M).astype(float); m = cnt.sum()
    return float((cnt * (cnt - 1)).sum() / (m * (m - 1)) * M)


def scan(c, groups):
    out = {}
    s0 = np.r_[0, (c[1:] - c[:-1]) % N]
    for rep, s in (("0->29", np.where(s0 == 0, 29, s0)), ("0..28", s0), ("0->30", np.where(s0 == 0, 30, s0)), ("s+1", s0 + 1)):
        for gname, g in groups.items():
            st = np.r_[True, g[1:] != g[:-1]]
            ss = s.copy(); ss[st] = 0
            tot = np.cumsum(ss); base = np.maximum.accumulate(np.where(st, tot, 0)); t = tot - base      # running total restarted in each group
            for M in range(2, 121):
                if M == N and rep in ("0->29", "0..28"): continue
                out[(rep, gname, M)] = ioc(t % M, M)
    return out


def nulls(m, groups, k=30):
    res = []
    for _ in range(k):
        x = rng.integers(0, N, m)
        for q in range(1, m):
            if x[q] == x[q - 1] and rng.random() < 0.81:
                while x[q] == x[q - 1]: x[q] = rng.integers(0, N)
        res.append(scan(x, groups))
    return res


def report(label, real, nul):
    z = {key: (v - np.mean([r[key] for r in nul])) / (np.std([r[key] for r in nul]) + 1e-12) for key, v in real.items()}
    top = sorted(z, key=lambda t: -z[t])[:5]
    zn = [max((r[key] - np.mean([q[key] for q in nul])) / (np.std([q[key] for q in nul]) + 1e-12) for key in r) for r in nul]
    print(f"{label}: {len(z)} totals; largest z " + "; ".join(f"{z[t]:+.1f} (IoC x M {real[t]:.3f}, steps {t[0]}, restart {t[1]}, M {t[2]})" for t in top))
    print(f"      the null texts' own largest z (in sample): {np.mean(zn):.1f} +- {np.std(zn):.1f}; outer ring 30, no restart: " + ", ".join(f"{t[0]} z {z[t]:+.1f}" for t in z if t[1] == "none" and t[2] == 30))


G = {"none": np.zeros(n, int), "section": sec, "sentence": cl, "word": w}
nul = nulls(n, G)
report("REAL unread text", scan(c, G), nul)
# control: Emerson through a clock, outer ring 30 = 29 runes + blank in random order
toks = agx_lib.english_tokens(); ring = rng.permutation(30); pos = {int(r): i for i, r in enumerate(ring)}   # symbol 29 = blank
for blank in (True, False):
    y = []; hand = 0; cur = int(rng.integers(0, N)); k = 0; ww = []; widx = 0
    while len(y) < n:
        wd = toks[k]; k += 1
        seq = list(wd) + ([29] if blank else [])
        for sym in seq:
            d = (pos[int(sym)] - hand) % 30
            if d == 0: d = 30
            hand = pos[int(sym)]; cur = (cur + d) % N
            if sym != 29 or True: y.append(cur); ww.append(widx)
        widx += 1
    y = np.array(y[:n]); ww = np.array(ww[:n])
    print(f"control, blank {'enciphered as a rune' if blank else 'not on the ring'}: doubles {int((y[1:] == y[:-1]).sum())}, rune counts IoC x 29 {ioc(y, N):.3f}")
    report("   control", scan(y, {"none": np.zeros(n, int), "word": ww}), [{k: v for k, v in r.items() if k[1] in ("none", "word")} for r in nul])
