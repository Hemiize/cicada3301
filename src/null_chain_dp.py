"""Decoder for the model 'doubles-free chain cipher + random null runes'.
The 86 surviving doubles are explained equally well by (a) a rule that removes 81 % of the
doubles and (b) a cipher that NEVER repeats a rune (c_i = c_(i-1) + step, step != 0) into
which about 10 % random null runes were inserted afterwards.  Under (b) every earlier
sweep is blind: a null shifts the key alignment and spoils two neighbouring differences.
Here the step is taken between consecutive REAL runes, and a dynamic programme decides
which runes are nulls:
   state  (j, g, m): rune j is real, the previous real rune is j - g (g - 1 nulls between),
                     key index m
   step   d = c_j - c_(j-g)
   shape A  plain = +-d +- K_m + t           (cipher-autokey plus stream)
   shape M  plain = +-d * K_m^(+-1) + t      (multiplicative step, never 0)
all 29 shifts t and all key offsets at once.  One key element may be skipped (cost).
Usage: null_chain_dp.py main|expr part parts [maxoffset]"""
import sys, os, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
_argv = sys.argv; sys.argv = ["x"]
import interrupt_dp as q
sys.argv = _argv
sys.stdout.reconfigure(encoding="utf-8")
import lp
from solved import S
from fingerprint import english_corpus

N = 29
NEG = np.float32(-1e9)
LAM_NULL = np.float32(np.log(0.10 / 29))
LAM_SKIP = np.float32(np.log(0.03))
BAD = np.float32(-12.0)                      # a step that the shape cannot produce (d = 0 or key 0 in shape M)
LT, UT = q.LT, q.UT
INV = np.array([0] + [pow(x, 27, N) for x in range(1, N)], dtype=np.int64)
G = 2                                        # largest gap: one null between two real runes
# shape W: step 1..28, x = step - 1, plain28 = +-x +- K (mod 28) + t, alphabet = Gematria without one rune
W_MISSING = [12, 22, 25, 11]                 # EO, OE, AE, J: never or almost never used in the solved plaintext
_LOGA = q._LOGA; _LOGU = q._LOGU
_i28 = np.arange(28)
LTW = []; UTW = []; WMAP = []
for _r in W_MISSING:
    _al = np.array([x for x in range(N) if x != _r])
    for _t in range(28):
        _m = _al[(_i28 + _t) % 28]
        LTW.append(_LOGA[np.ix_(_m, _m)].ravel()); UTW.append(_LOGU[_m]); WMAP.append(_m)
LTW = np.stack(LTW).astype(np.float32); UTW = np.stack(UTW).astype(np.float32)
WVARIANTS = [("W", cs, sg) for cs in (1, -1) for sg in (1, -1)]
VARIANTS = [("A", cs, sg) for cs in (1, -1) for sg in (1, -1)] + [("M", cs, e) for cs in (1, -1) for e in (1, -1)]


def plain_arrays(c, K, variant):
    """P[g][j] (M,) int32 plaintext base values, PEN[g][j] (M,) float32 penalties."""
    shape, cs, x = variant
    n = len(c)
    P = {}; PEN = {}
    Kx = K if (shape == "A" or x == 1) else INV[K]
    kz = (K == 0)
    for g in range(1, G + 1):
        d = (c[g:] - c[:-g]) % N                              # index j - g
        if shape == "A":
            v = (cs * d[:, None] + x * K[None, :]) % N
            pen = np.zeros(v.shape, np.float32)
        elif shape == "W":
            v = (cs * (d[:, None] - 1) + x * K[None, :]) % 28          # K is the raw key mod 28 here
            pen = np.where(d[:, None] == 0, BAD, np.float32(0)).astype(np.float32) + np.zeros(v.shape, np.float32)
        else:
            v = (cs * d[:, None] * Kx[None, :]) % N
            pen = np.where((d[:, None] == 0) | kz[None, :], BAD, np.float32(0)).astype(np.float32)
        P[g] = v.astype(np.int32); PEN[g] = pen
    return P, PEN


def dp(c, K, variants=VARIANTS, want_trace=None):
    """c: runes (n,), K: key (M,) mod 29.  Returns (score, m_end, t, variant index).
    want_trace = (variant index, t): returns (score, text) with backpointers (use a short K)."""
    n = len(c); M = len(K)
    best = (-1e9, 0, 0, 0)
    for vi, variant in enumerate(variants):
        if want_trace is not None and vi != want_trace[0]:
            continue
        P, PEN = plain_arrays(c, K, variant)
        if variant[0] == "W":
            LTt, UTt, B = LTW, UTW, 28
        else:
            LTt, UTt, B = LT, UT, N
        T = LTt.shape[0]
        Sc = {}; BP = {}
        for j in range(1, n):
            for g in range(1, G + 1):
                i = j - g
                if i < 0:
                    continue
                cur = P[g][i]; pen = PEN[g][i]                 # d = c_j - c_i lives at row i of P[g]
                cands = []; tags = []
                if i <= 1:                                     # start: rune i is the first real rune
                    cands.append(UTt[:, cur] + pen[None, :] + i * LAM_NULL + (g - 1) * LAM_NULL); tags.append((0, 0))
                for g2 in range(1, G + 1):
                    if (i, g2) not in Sc:
                        continue
                    prev = Sc[(i, g2)]; pp = P[g2][i - g2]
                    a = np.full((T, M), NEG, np.float32)
                    a[:, 1:] = prev[:, :-1] + LTt[:, pp[:-1] * B + cur[1:]] + pen[None, 1:] + (g - 1) * LAM_NULL
                    cands.append(a); tags.append((g2, 1))
                    if g == 1:
                        b = np.full((T, M), NEG, np.float32)
                        b[:, 2:] = prev[:, :-2] + LTt[:, pp[:-2] * B + cur[2:]] + pen[None, 2:] + LAM_SKIP
                        cands.append(b); tags.append((g2, 2))
                if not cands:
                    continue
                if want_trace is None:
                    r = cands[0]
                    for a in cands[1:]:
                        r = np.maximum(r, a)
                    Sc[(j, g)] = r
                else:
                    st = np.stack(cands); am = st.argmax(0)
                    Sc[(j, g)] = st.max(0); BP[(j, g)] = (am[want_trace[1]], tags)
            for key in [k for k in Sc if k[0] < j - G]:
                del Sc[key]
        fin = None; fk = None
        for j in (n - 1, n - 2):
            for g in range(1, G + 1):
                if (j, g) in Sc:
                    a = Sc[(j, g)] + (n - 1 - j) * LAM_NULL
                    if want_trace is not None:
                        v = float(a[want_trace[1]].max())
                        if fin is None or v > fin:
                            fin = v; fk = (j, g, int(a[want_trace[1]].argmax()))
                    else:
                        fin = a if fin is None else np.maximum(fin, a)
        if want_trace is not None:
            t = want_trace[1]; j, g, m = fk; out = []
            while True:
                i = j - g
                pv = int(P[g][i][m])
                sym = lp.to_latin([int(WMAP[t][pv])]) if variant[0] == "W" else lp.to_latin([(pv + t) % N])
                if g == 2:
                    sym = "[" + lp.to_latin([int(c[j - 1])]) + "]" + sym
                am, tags = BP[(j, g)]
                g2, step = tags[int(am[m])]
                out.append(sym)
                if g2 == 0:
                    break
                if step == 2:
                    out.append("_")
                j, g, m = i, g2, m - step
            return fin, "".join(reversed(out))
        jj = int(fin.argmax()); t, m = divmod(jj, M)
        if fin[t, m] > best[0]:
            best = (float(fin[t, m]), m, t, vi)
    return best


def trace(c, K, sc, variants=VARIANTS):
    score, m_end, t, vi = sc
    lo = max(0, m_end - len(c) - 12)
    return dp(c, K[lo:m_end + 1], variants=variants, want_trace=(vi, t))


def chain_encrypt(plain, key, rng, shape, q_null=0.10):
    """Control: chain cipher on the plaintext, then random nulls."""
    out = [int(rng.integers(0, N))]; real = out[0]; j = 0
    for p in plain:
        while rng.random() < q_null:
            out.append(int(rng.integers(0, N)))
        k = int(key[j]) % N; j += 1
        if shape == "M":
            while k == 0:
                k = int(key[j]) % N; j += 1
            d = ((p + 1) * k) % N                            # plaintext values 1..28
        elif shape == "W":
            pw = p if p < 12 else p - 1                      # alphabet without EO (plaintext must not contain EO)
            d = 1 + (pw + int(key[j - 1])) % 28
        else:
            d = (p + k) % N
        real = (real + d) % N; out.append(real)
    return np.array(out)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "test"
    part = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    parts = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    MAXOFF = int(sys.argv[4]) if len(sys.argv) > 4 else (3000 if mode == "main" else 300)
    NR = 120
    t0 = time.time()
    rng = np.random.default_rng(31)
    wins = [(f"sec {k}", np.array(lp.idx(S[k])[:NR + 1], dtype=np.int64)) for k in (7, 8, 9, 11, 12, 13, 14, 15)]
    if mode == "main":
        import shift_sweep as ss
        import shift_sweep3 as s3
        funcs, _ = s3.build()
        streams = dict(ss.STREAMS); streams.update(funcs)
        streams = {k: np.asarray(v) for k, v in streams.items() if len(v) >= 3000}
    else:
        os.environ["EXPR_NOFF"] = str(MAXOFF + 1)
        import expr_sweep as e
        l1 = e.gen_level1()
        streams = dict(l1)
        if mode == "expr":
            streams.update(e.gen_level2(l1))
    Mlen = MAXOFF + NR + 45
    SHAPE_W = os.environ.get("CHAIN_SHAPES", "AM") == "W"
    VS = WVARIANTS if SHAPE_W else VARIANTS
    KMOD = 28 if SHAPE_W else N
    names = sorted(streams)
    print(f"{len(names)} streams, key offsets 0-{MAXOFF}, first {NR + 1} runes of every section, largest gap {G}  [{time.time() - t0:.0f}s]"); sys.stdout.flush()
    if part == 0:
        pk = "primes" if "primes" in streams else ("p_n" if "p_n" in streams else names[0])
        key = (np.asarray(streams[pk][:Mlen]) % KMOD).astype(np.int64)
        if q.LM_CORPUS == "docstrings":
            _src = english_corpus(9000)[4000:4400]
        else:
            from fingerprint import prose_corpus
            _src = prose_corpus(q.LM_CORPUS, "test")[4000:4400]
        eng = np.array([x for x in _src if x < 28 and x != 12])[:NR + 4]
        for shape in (("W",) if SHAPE_W else ("A", "M")):
            ct = chain_encrypt(eng, key[77:], rng, shape)[:NR + 1]
            sc = dp(ct, key, variants=VS)
            s2, txt = trace(ct, key, sc, variants=VS)
            print(f"control shape {shape} (English, chain cipher, 10 % nulls, key {pk} from offset 77): {sc[0]:.1f} variant {VS[sc[3]]} t={sc[2]} end {sc[1]}\n   {txt}")
            sys.stdout.flush()
        rk = rng.integers(0, KMOD, Mlen)
        print("noise (random key): " + ", ".join(f"{dp(w, rk, variants=VS)[0]:.1f}" for _, w in wins[:3])); sys.stdout.flush()
    best = {w: (-1e9, "") for w, _ in wins}
    count = 0; last = time.time()
    THR = float(os.environ.get("CHAIN_THR", "-372"))
    for j, nm in enumerate(names):
        if j % parts != part:
            continue
        K = (np.asarray(streams[nm][:Mlen]) % KMOD).astype(np.int64)
        if len(K) < NR + 60 or np.bincount(K, minlength=N).max() > 0.13 * len(K):
            continue
        count += 1
        for w, c in wins:
            sc = dp(c, K, variants=VS)
            if sc[0] > best[w][0]:
                best[w] = (sc[0], f"{nm} {VS[sc[3]]} t={sc[2]} end {sc[1]}")
                if sc[0] > THR:
                    s2, txt = trace(c, K, sc, variants=VS)
                    print(f"   candidate {w}: {sc[0]:.1f} {nm} {VS[sc[3]]} t={sc[2]} end {sc[1]}: {txt}"); sys.stdout.flush()
        if time.time() - last > 300 or mode == "main":
            last = time.time()
            print(f"  {count} streams ({nm}), best so far {max(best.values())[0]:.1f}  [{time.time() - t0:.0f}s]"); sys.stdout.flush()
    print(f"\n{count} streams. Best per window:")
    for w, _ in wins:
        print(f"  {w:8s}: {best[w][0]:7.1f}  {best[w][1]}")
