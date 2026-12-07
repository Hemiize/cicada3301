"""Digits of mathematical constants as running keys.
Flat rune counts need a key that is spread evenly over 0..28 and never repeats; the digits of an
irrational number in base 29 are exactly that, and need no outside material.
Constants (computed here with integer arithmetic): pi, e, phi, ln 2, ln 3, pi^2, 1/pi, 1/e, sqrt(pi),
sqrt(n) for the primes up to 29 and for 6, 3301, 1033.
Digit schemes: base 29, base 28, base 10, pairs and triples of decimal digits mod 29 (every phase,
with and without the integer part), bytes mod 29.
Tests per stream:
  T1  tableau-free: the table 'key value x rune' (and 'key value x non-zero step') at every key
      offset, for the whole text with the key running through and for every titled segment with
      the key restarting.  Any substitution table, any constant.
  T2  word drag (word_drag.py): every long cipher word at every offset, four shapes.
Usage: const_digits.py control | const_digits.py part parts"""
import sys, os, time
import numpy as np
from math import isqrt
sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lp
from solved import S
N = 29
ND29 = 46000                                   # base-29 digits wanted
P = int(ND29 * 4.86) + 400                     # bits of precision (log2 29 = 4.858)
ONE = 1 << P
try:
    sys.set_int_max_str_digits(0)
except Exception:
    pass


def atan_inv(x):
    """atan(1/x) * 2^P"""
    total = 0; power = ONE // x; x2 = x * x; k = 0; sign = 1
    while power:
        total += sign * (power // (2 * k + 1)); power //= x2; k += 1; sign = -sign
    return total


def atanh_inv(x):
    total = 0; power = ONE // x; x2 = x * x; k = 0
    while power:
        total += power // (2 * k + 1); power //= x2; k += 1
    return total


def constants():
    c = {}
    pi = 16 * atan_inv(5) - 4 * atan_inv(239); c["pi"] = pi
    e = 0; term = ONE; k = 0
    while term:
        e += term; k += 1; term //= k
    c["e"] = e
    for n in (2, 3, 5, 6, 7, 11, 13, 17, 19, 23, 29, 3301, 1033):
        c[f"sqrt({n})"] = isqrt(n << (2 * P))
    c["phi"] = (ONE + c["sqrt(5)"]) // 2
    ln2 = 2 * atanh_inv(3); c["ln 2"] = ln2; c["ln 3"] = ln2 + 2 * atanh_inv(5)
    c["pi^2"] = (pi * pi) >> P; c["1/pi"] = (ONE << P) // pi; c["1/e"] = (ONE << P) // e; c["sqrt(pi)"] = isqrt(pi << P)
    return c


def frac_digits(v, base, n):
    """first n digits of the fraction of v / 2^P in the given base"""
    f = v & (ONE - 1); big = (f * base ** n) >> P
    out = np.zeros(n, dtype=np.int64)
    # convert through a decimal-free route: repeated divmod by base^k chunks
    chunk = 400; bc = base ** chunk; parts = []
    while big:
        big, r = divmod(big, bc); parts.append(r)
    digs = []
    for r in parts:
        for _ in range(chunk):
            r, d = divmod(r, base); digs.append(d)
    digs = digs[:n] + [0] * max(0, n - len(digs))
    out[:] = digs[::-1][-n:] if len(digs) >= n else digs[::-1]
    return out


def streams(c):
    for name, v in c.items():
        ip = v >> P
        b29 = frac_digits(v, 29, ND29); yield f"{name}, base 29", b29, 29
        yield f"{name}, base 28", frac_digits(v, 28, ND29), 28
        nd = int(ND29 * 1.46); d10 = frac_digits(v, 10, nd); yield f"{name}, decimal digits", d10, 10
        full = np.concatenate([np.array([int(ch) for ch in str(ip)], dtype=np.int64), d10])
        for lab, dd in (("fraction", d10), ("with integer part", full)):
            for ph in (0, 1):
                x = dd[ph:]; m = len(x) // 2 * 2; yield f"{name}, decimal pairs mod 29, {lab}, phase {ph}", (x[0:m:2] * 10 + x[1:m:2]) % N, 29
            for ph in (0, 1, 2):
                x = dd[ph:]; m = len(x) // 3 * 3; yield f"{name}, decimal triples mod 29, {lab}, phase {ph}", (x[0:m:3] * 100 + x[1:m:3] * 10 + x[2:m:3]) % N, 29
        yield f"{name}, bytes mod 29", frac_digits(v, 256, int(ND29 * 0.6)) % N, 29


def tab(s, c, noff, R, B=64):
    """z of the chi-square of the table (key value x symbol) for every key offset 0..noff-1; key index = position"""
    nr = len(c); col = np.bincount(c, minlength=N).astype(float); out = np.empty(noff); n = np.arange(nr)
    for a in range(0, noff, B):
        o = np.arange(a, min(a + B, noff)); nb = len(o)
        key = s[o[:, None] + n[None, :]]
        t = np.bincount(((np.arange(nb) * (R * N))[:, None] + key * N + c[None, :]).ravel(), minlength=nb * R * N).reshape(nb, R, N).astype(float)
        row = t.sum(2, keepdims=True); ex = row * col[None, None, :] / nr
        with np.errstate(divide="ignore", invalid="ignore"):
            x = np.where(ex > 0, (t - ex) ** 2 / ex, 0).sum((1, 2))
        df = ((row[:, :, 0] > 0).sum(1) - 1) * ((col > 0).sum() - 1)
        out[a:a + nb] = (x - df) / np.sqrt(2 * np.maximum(df, 1))
    return out


def windows():
    secs = {k: np.array(lp.idx(S[k]), dtype=np.int64) for k in range(7, 16)}
    whole = np.concatenate([secs[k] for k in range(7, 16)])
    W = [("whole text", whole)]
    cuts = {7: [0], 8: [0, 119, 812], 9: [0], 11: [0], 12: [0], 13: [0, 1433], 14: [0, 1468], 15: [0, 3008]}
    for k, cs in cuts.items():
        ends = cs[1:] + [len(secs[k])]
        for a, b in zip(cs, ends):
            if b - a >= 250:
                W.append((f"section {k} from {a}", secs[k][a:b]))
    out = []
    for nm, r in W:
        out.append((nm, "runes", r))
        d = (r[1:] - r[:-1]) % N
        out.append((nm, "steps", d))            # zero steps kept as their own symbol; they are 0.7 %
    return out


if __name__ == "__main__":
    mode = sys.argv[1]; t0 = time.time(); rng = np.random.default_rng(9)
    C = constants(); print(f"{len(C)} constants computed to {P} bits  [{int(time.time() - t0)}s]", flush=True)
    b = frac_digits(C["pi"], 10, 30); print("check, pi decimals:", "".join(map(str, b)), "| e:", "".join(map(str, frac_digits(C["e"], 10, 30))), "| sqrt 2:", "".join(map(str, frac_digits(C["sqrt(2)"], 10, 30))), "| ln 2:", "".join(map(str, frac_digits(C["ln 2"], 10, 30))))
    WIN = windows()
    if mode == "control":
        from fingerprint import prose_corpus
        s = frac_digits(C["pi"], 29, ND29); whole = WIN[0][2]
        eng = np.array(prose_corpus("runes", "train")[:len(whole)]); T = np.array([rng.permutation(N) for _ in range(N)])
        enc = T[s[4321:4321 + len(eng)], eng]; nulls = rng.random(len(eng)) < 0.10; enc = np.where(nulls, rng.integers(0, N, len(eng)), enc)
        z = tab(s, enc, 6000, 29)
        print(f"control: English under pi in base 29 at offset 4321, any table, 10 % fillers: z {z.max():.1f} at offset {int(z.argmax())}; other offsets mean {np.delete(z, z.argmax()).mean():+.2f}, sd {np.delete(z, z.argmax()).std():.2f}, largest {np.sort(z)[-2]:.2f}")
        seg = enc[:700]; z = tab(s, seg, 6000, 29); print(f"   a 700-rune segment of it: z {z[4321]:.1f} at the right offset, largest elsewhere {np.delete(z, 4321).max():.2f}")
        sys.exit()
    part, parts = int(sys.argv[2]), int(sys.argv[3])
    import word_drag as WD
    D = WD.build_dict(); cw = WD.unsolved()
    stats = {}; best = []; dragbest = []; count = 0
    for i, (name, s, R) in enumerate(streams(C)):
        if i % parts != part:
            continue
        count += 1
        for wn, view, c in WIN:
            noff = min(len(s) - len(c) - 1, 30000)
            if noff < 10:
                continue
            z = tab(s, c, noff, R)
            key = (wn, view); st = stats.setdefault(key, [0, 0.0, 0.0]); st[0] += len(z); st[1] += float(z.sum()); st[2] += float((z * z).sum())
            o = int(z.argmax()); best.append((float(z[o]), key, name, o))
        res = WD.drag(cw, s % N, D); top = max(res.items(), key=lambda kv: kv[1]); dragbest.append((top[1], name, top[0]))
        print(f"  {count} streams done ({name})  [{int(time.time() - t0)}s]", flush=True)
    rows = []
    for z, key, name, o in best:
        n, a, q = stats[key]; m = a / n; sd = np.sqrt(max(q / n - m * m, 1e-12)); rows.append(((z - m) / sd, z, key, name, o))
    rows.sort(reverse=True)
    tot = sum(v[0] for v in stats.values())
    print(f"\n{count} streams, {tot:,} tests. Largest standardised values (a true key gives 30 or more on a segment, hundreds on the whole text; noise maximum about 5.5):")
    for zz, z, key, name, o in rows[:12]:
        print(f"   {zz:6.2f}  {key[0]} ({key[1]})  {name}  offset {o}")
    dragbest.sort(reverse=True)
    print("word drag, most words with a hit (noise 0-6, the right stream gives over 150): " + "; ".join(f"{a} [{n}, {k[0]} p = {k[1]}]" for a, n, k in dragbest[:4]))
    print(f"[{int(time.time() - t0)}s]")
