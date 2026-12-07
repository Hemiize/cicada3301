"""Interrupter-tolerant decode (the dynamic programme of interrupt_dp.py) for
  A. the five titled starts found on the page images (section 8 at 119 and 812, 13 at 1433,
     14 at 1468, 15 at 3008), which no prefix sweep has used as a key start so far:
     additive on runes and on differences, mod 29, exactly as interrupt_dp_expr.py;
  B. the step domain of the EA lead, at all 14 titled starts:
     'mult'  step = n(p) * k (mod 29), runes numbered 1..29 (EA = 0 = a repeated cipher rune).
             In discrete logarithms (base 2) this is additive mod 28: y = a + kappa.
             Key forms: kappa = dlog(K mod 29) (zeros of the key dropped) and kappa = K mod 28.
     'add28' step - 1 = p + k (mod 28), runes numbered 0..27, EA written as a repeat.
     Doubles are taken out of the symbol stream (they are the EA runes).  All 28 constants t,
     both signs of symbol and key, nulls and key skips allowed.
Streams: the one- and two-level enumerated sequences (expr_sweep), key offsets 0..300.
Usage: seg_dp.py control | seg_dp.py run part parts"""
import sys, os, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_argv = sys.argv; sys.argv = ["x"]
import expr_sweep as e
import interrupt_dp as q
sys.argv = _argv
sys.stdout.reconfigure(encoding="utf-8")
import lp
from solved import S
from fingerprint import prose_corpus
N = 29; NR = 120; MK = 301 + NR + 40
NEG = np.float32(-1e9)
DLOG = np.zeros(N, dtype=np.int64); _v = 1
for _e in range(28):
    DLOG[_v] = _e; _v = _v * 2 % N
STARTS = [(7, 0), (8, 0), (8, 119), (8, 812), (9, 0), (11, 0), (12, 0), (13, 0), (13, 1433), (14, 0), (14, 1468), (15, 0), (15, 3008)]
NEW = [(8, 119), (8, 812), (13, 1433), (14, 1468), (15, 3008)]


class DP:
    """the lattice of interrupt_dp.dp for an alphabet of M symbols with its own language model"""
    def __init__(self, M, corpus):
        self.M = M
        A = np.full((M, M), 0.5)
        np.add.at(A, (corpus[:-1], corpus[1:]), 1)
        la = np.log(A / A.sum(1, keepdims=True)).astype(np.float32)
        u = np.bincount(corpus, minlength=M) + 0.5; lu = np.log(u / u.sum()).astype(np.float32)
        i = np.arange(M)
        self.LT = np.stack([la[np.ix_((i + t) % M, (i + t) % M)].ravel() for t in range(M)])
        self.UT = np.stack([lu[(i + t) % M] for t in range(M)])
        self.NULL = np.float32(np.log(0.08 / M)); self.SKIP = np.float32(np.log(0.05))

    def run(self, sym, K):
        M = self.M; LT = self.LT; UT = self.UT; n = len(sym); W = len(K); best = (-1e9, 0, 0, 0, 0)
        for cs in (1, -1):
            for sg in (1, -1):
                P = ((cs * sym[:, None] + sg * K[None, :]) % M).astype(np.int32)
                S1 = UT[:, P[0]].copy(); S2 = np.full((M, W), NEG, np.float32); S3 = np.full((M, W), NEG, np.float32)
                for i in range(1, n):
                    cur = P[i]; new = np.full((M, W), NEG, np.float32)
                    new[:, 1:] = S1[:, :-1] + LT[:, P[i - 1, :-1] * M + cur[1:]]
                    np.maximum(new[:, 2:], S1[:, :-2] + self.SKIP + LT[:, P[i - 1, :-2] * M + cur[2:]], out=new[:, 2:])
                    if i >= 2:
                        np.maximum(new[:, 1:], S2[:, :-1] + self.NULL + LT[:, P[i - 2, :-1] * M + cur[1:]], out=new[:, 1:])
                    else:
                        np.maximum(new, self.NULL + UT[:, cur], out=new)
                    if i >= 3:
                        np.maximum(new[:, 1:], S3[:, :-1] + 2 * self.NULL + LT[:, P[i - 3, :-1] * M + cur[1:]], out=new[:, 1:])
                    S3, S2, S1 = S2, S1, new
                fin = np.maximum(S1, S2 + self.NULL); j = int(fin.argmax()); t, m = divmod(j, W)
                if fin[t, m] > best[0]:
                    best = (float(fin[t, m]), m, t, cs, sg)
        return best

    def read(self, sym, K, m_end, t, cs, sg, names):
        """plain reading without interrupters, aligned so that the last symbol sits at key index m_end"""
        n = len(sym); a = m_end - n + 1
        if a < 0:
            return ""
        p = (cs * sym + sg * K[a:a + n] + t) % self.M
        return "".join(names[int(x)] for x in p)


_c = np.array(prose_corpus("runes", "train"), dtype=np.int64); _c = _c[_c != 28]
MULT = DP(28, DLOG[_c + 1])                    # symbols = dlog of the rune number 1..28
ADD28 = DP(28, _c)                             # symbols = rune index 0..27
INV = np.zeros(28, dtype=np.int64); INV[DLOG[np.arange(1, 29)]] = np.arange(28)       # dlog value -> rune index
NAME_M = [lp.LAT[int(INV[a])] for a in range(28)]; NAME_A = [lp.LAT[a] for a in range(28)]


def step_windows():
    out = []
    for k, a in STARTS:
        r = np.array(lp.idx(S[k]), dtype=np.int64)[max(a - 1, 0):a + NR + 40]
        st = (r[1:] - r[:-1]) % N
        if a == 0:
            pass                                 # the first rune has no step; the window starts at the second rune
        st = st[st > 0][:NR]
        out.append((f"sec {k} from {a}", DLOG[st], st - 1))
    return out


def new_windows():
    out = []
    for k, a in NEW:
        c = np.array(lp.idx(S[k]), dtype=np.int64)[a:a + NR + 1]
        out.append((f"sec {k} from {a} runes", c[:NR])); out.append((f"sec {k} from {a} differences", (c[1:] - c[:-1]) % N))
    return out


def key_forms(v):
    """v: integer sequence (may be object dtype) -> kappa streams for the two step models"""
    if v.dtype == object:
        k29 = np.array([int(x % N) for x in v[:MK + 60]], dtype=np.int64); k28 = np.array([int(x % 28) for x in v[:MK]], dtype=np.int64)
    else:
        k29 = (v[:MK + 60] % N).astype(np.int64); k28 = (v[:MK] % 28).astype(np.int64)
    nz = k29[k29 > 0][:MK]
    return k29[:MK], DLOG[nz], k28


if __name__ == "__main__":
    mode = sys.argv[1]; t0 = time.time(); rng = np.random.default_rng(21)
    SW = step_windows(); NW = new_windows()
    if mode == "control":
        eng = np.array(prose_corpus("runes", "test")[2000:2000 + 400], dtype=np.int64)
        pr = np.asarray(e.PR[:4000]).astype(np.int64); k29 = pr % N; key = k29[k29 > 0]
        # English through the multiplying chain with the primes as key from offset 77, 3 % key skips
        c = [int(rng.integers(0, N))]; j = 77
        for p in eng:
            if rng.random() < 0.03:
                j += 1
            c.append((c[-1] + (p + 1) * key[j]) % N); j += 1
        c = np.array(c); st = (c[1:] - c[:-1]) % N; print(f"control text: doubles {100 * (st == 0).mean():.2f} %")
        sym = DLOG[st[st > 0][:NR]]; kap = DLOG[key[:MK]]
        sc = MULT.run(sym, kap); print(f"control 'mult' (English, primes from offset 77, 3 % key skips): {sc[0]:.1f}, ends at key index {sc[1]}")
        c2 = [int(rng.integers(0, N))]
        for i, p in enumerate(eng):
            c2.append((c2[-1] + (p + 1) * key[77 + i]) % N)
        c2 = np.array(c2); st2 = (c2[1:] - c2[:-1]) % N; sym2 = DLOG[st2[st2 > 0][:NR]]; sc = MULT.run(sym2, kap)
        print(f"   without skips: {sc[0]:.1f}; reading: {MULT.read(sym2, kap, sc[1], sc[2], sc[3], sc[4], NAME_M)}")
        # 28-step additive chain, key = primes mod 28
        k28 = pr % 28; c3 = [int(rng.integers(0, N))]; j = 77
        for p in eng:
            if p == 28:
                c3.append(c3[-1]); continue
            if rng.random() < 0.03:
                j += 1
            c3.append((c3[-1] + 1 + (p + k28[j]) % 28) % N); j += 1
        c3 = np.array(c3); st3 = (c3[1:] - c3[:-1]) % N; sym3 = st3[st3 > 0][:NR] - 1; sc = ADD28.run(sym3, k28[:MK])
        print(f"control 'add28' (primes mod 28 from offset 77, 3 % key skips): {sc[0]:.1f}, ends at key index {sc[1]}")
        nz = []
        for _ in range(6):
            rk = rng.integers(0, 28, MK)
            nz.append(max(max(MULT.run(w[1], rk)[0], ADD28.run(w[2], rk)[0]) for w in SW[:4]))
        print("noise (random keys, real windows), best of 4 windows and both models: " + ", ".join(f"{x:.1f}" for x in nz))
        t1 = time.time(); MULT.run(SW[0][1], rng.integers(0, 28, MK)); print(f"one run: {time.time() - t1:.2f}s")
        sys.exit()
    part, parts = int(sys.argv[2]), int(sys.argv[3])
    l1 = e.gen_level1(); l2 = e.gen_level2(l1); streams = dict(l1); streams.update(l2)
    best = {}; count = 0; last = time.time()

    def note(w, sc, label, extra=""):
        if w not in best or sc[0] > best[w][0]:
            best[w] = (sc[0], label + extra)

    for j, (nm, v) in enumerate(streams.items()):
        if j % parts != part:
            continue
        v = np.asarray(v); k29, kap, k28 = key_forms(v)
        if len(k29) < MK or np.bincount(k29, minlength=N).max() > 0.15 * MK:
            continue
        count += 1
        for w, sym in NW:                                         # A: the classic additive decode at the new starts
            sc = q.dp(sym, k29); note("A " + w, sc, f"{nm} end {sc[1]} t={sc[2]} c{sc[3]:+d} s{sc[4]:+d}")
            if sc[0] > -355:
                s2, txt, m = q.trace(sym, k29, sc[1], sc[2], sc[3], sc[4]); print(f"   candidate A {w}: {sc[0]:.1f} {nm}: {txt}", flush=True)
        for w, ym, xa in SW:                                      # B: the step domain
            if len(kap) >= MK - 40 and np.bincount(kap, minlength=28).max() <= 0.15 * len(kap):
                sc = MULT.run(ym, kap); note("mult/dlog key " + w, sc, f"{nm} end {sc[1]} t={sc[2]} c{sc[3]:+d} s{sc[4]:+d}")
                if sc[0] > -350:
                    print(f"   candidate mult/dlog key {w}: {sc[0]:.1f} {nm}: {MULT.read(ym, kap, sc[1], sc[2], sc[3], sc[4], NAME_M)}", flush=True)
            if np.bincount(k28, minlength=28).max() <= 0.15 * MK:
                sc = MULT.run(ym, k28); note("mult/exponent key " + w, sc, f"{nm} end {sc[1]} t={sc[2]} c{sc[3]:+d} s{sc[4]:+d}")
                if sc[0] > -350:
                    print(f"   candidate mult/exponent key {w}: {sc[0]:.1f} {nm}: {MULT.read(ym, k28, sc[1], sc[2], sc[3], sc[4], NAME_M)}", flush=True)
                sc = ADD28.run(xa, k28); note("add28 " + w, sc, f"{nm} end {sc[1]} t={sc[2]} c{sc[3]:+d} s{sc[4]:+d}")
                if sc[0] > -350:
                    print(f"   candidate add28 {w}: {sc[0]:.1f} {nm}: {ADD28.read(xa, k28, sc[1], sc[2], sc[3], sc[4], NAME_A)}", flush=True)
        if time.time() - last > 300:
            last = time.time(); print(f"  {count} streams, best so far {max(b[0] for b in best.values()):.1f}  [{time.time() - t0:.0f}s]", flush=True)
    print(f"\n{count} streams. Best per window and model:")
    for w in sorted(best):
        print(f"  {w:46s}: {best[w][0]:7.1f}  {best[w][1]}")
    print(f"[{time.time() - t0:.0f}s]")
