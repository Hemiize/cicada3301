"""Decode sweep that tolerates interrupters.  The solved pages skip the key at some runes
(an unencrypted F); every earlier sweep here needed the key to stay aligned over 30-60
runes.  Here the alignment is free: a dynamic programme over (cipher position, key
position) finds the best-scoring English reading of the first runes of a section when
  - a cipher rune may be a null / interrupter (the key does not advance), and
  - a key element may be skipped,
at any place and any number of times (each costs a penalty).
plaintext = (+-sym +- stream + t) mod 29, all 29 t, sym = cipher runes or cipher
differences, every key offset at once (the lattice is shared between offsets).
Usage: interrupt_dp.py part parts [nrunes]"""
import sys, os, time
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
from fingerprint import english_corpus

N = 29
NEG = np.float32(-1e9)
LAM_NULL = np.float32(np.log(0.08 / 29))     # a null rune: chance 0.08, any of 29 runes
LAM_SKIP = np.float32(np.log(0.05))          # a skipped key element

LM_CORPUS = os.environ.get("LM_CORPUS", "docstrings")       # docstrings | runes | letters (Emerson prose)
if LM_CORPUS == "docstrings":
    _corpus = english_corpus(60000)
else:
    from fingerprint import prose_corpus
    _corpus = prose_corpus(LM_CORPUS, "train")
_A = np.full((N, N), 0.5)
for _a, _b in zip(_corpus, _corpus[1:]):
    _A[_a, _b] += 1
_LOGA = np.log(_A / _A.sum(1, keepdims=True)).astype(np.float32)
_u = np.bincount(_corpus, minlength=N) + 0.5
_LOGU = np.log(_u / _u.sum()).astype(np.float32)
_i = np.arange(N)
LT = np.stack([_LOGA[np.ix_((_i + t) % N, (_i + t) % N)].ravel() for t in range(N)])   # LT[t][a * 29 + b] = log P(b + t | a + t)
UT = np.stack([_LOGU[(_i + t) % N] for t in range(N)])                                  # UT[t][a] = log P(a + t)


def dp(sym, K):
    """Best score over all key offsets, shifts t and the four sign variants.
    Returns (score, key index of the last rune, t, cs, sg)."""
    n = len(sym); M = len(K)
    best = (-1e9, 0, 0, 0, 0)
    for cs in (1, -1):
        for sg in (1, -1):
            P = ((cs * sym[:, None] + sg * K[None, :]) % N).astype(np.int32)       # (n, M)
            S1 = UT[:, P[0]].copy()                 # S[i-1]
            S2 = np.full((N, M), NEG, np.float32)   # S[i-2]
            S3 = np.full((N, M), NEG, np.float32)
            for i in range(1, n):
                cur = P[i]
                new = np.full((N, M), NEG, np.float32)
                new[:, 1:] = S1[:, :-1] + LT[:, P[i - 1, :-1] * N + cur[1:]]                                   # consecutive
                np.maximum(new[:, 2:], S1[:, :-2] + LAM_SKIP + LT[:, P[i - 1, :-2] * N + cur[2:]], out=new[:, 2:])   # one key element skipped
                if i >= 2:
                    np.maximum(new[:, 1:], S2[:, :-1] + LAM_NULL + LT[:, P[i - 2, :-1] * N + cur[1:]], out=new[:, 1:])   # rune i-1 is a null
                else:
                    np.maximum(new, LAM_NULL + UT[:, cur], out=new)                                           # rune 0 is a null
                if i >= 3:
                    np.maximum(new[:, 1:], S3[:, :-1] + 2 * LAM_NULL + LT[:, P[i - 3, :-1] * N + cur[1:]], out=new[:, 1:])   # two nulls
                S3, S2, S1 = S2, S1, new
            fin = np.maximum(S1, S2 + LAM_NULL)
            j = int(fin.argmax()); t, m = divmod(j, M)
            if fin[t, m] > best[0]:
                best = (float(fin[t, m]), m, t, cs, sg)
    return best


def trace(sym, K, m_end, t, cs, sg, width=None):
    """Recompute the best path that ends near key index m_end and return (score, text);
    nulls are shown in brackets, a skipped key element as '_'."""
    n = len(sym)
    lo = max(0, m_end - 3 * n); hi = min(len(K), m_end + 3)
    Kw = K[lo:hi]; M = len(Kw)
    P = (cs * sym[:, None] + sg * Kw[None, :]) % N
    lt, ut = LT[t], UT[t]
    Sc = np.full((n, M), -1e9); bp = np.zeros((n, M), dtype=np.int8)
    Sc[0] = ut[P[0]]
    for i in range(1, n):
        for m in range(M):
            cand = []
            if m >= 1:
                cand.append((Sc[i - 1, m - 1] + lt[P[i - 1, m - 1] * N + P[i, m]], 1))
            if m >= 2:
                cand.append((Sc[i - 1, m - 2] + LAM_SKIP + lt[P[i - 1, m - 2] * N + P[i, m]], 2))
            if i >= 2 and m >= 1:
                cand.append((Sc[i - 2, m - 1] + LAM_NULL + lt[P[i - 2, m - 1] * N + P[i, m]], 3))
            if i == 1:
                cand.append((LAM_NULL + ut[P[i, m]], 5))
            if i >= 3 and m >= 1:
                cand.append((Sc[i - 3, m - 1] + 2 * LAM_NULL + lt[P[i - 3, m - 1] * N + P[i, m]], 4))
            if cand:
                Sc[i, m], bp[i, m] = max(cand)
    i = n - 1; m = int(Sc[i].argmax()); score = float(Sc[i, m])
    out = []
    while True:
        out.append(lp.to_latin([int((P[i, m] + t) % N)]))
        b = bp[i, m]
        if i == 0 or b == 0:
            break
        if b == 1:
            i, m = i - 1, m - 1
        elif b == 2:
            out.append("_"); i, m = i - 1, m - 2
        elif b == 3:
            out.append("[" + lp.to_latin([int(sym[i - 1])]) + "]"); i, m = i - 2, m - 1
        elif b == 4:
            out.append("[" + lp.to_latin([int(sym[i - 1])]) + "]"); out.append("[" + lp.to_latin([int(sym[i - 2])]) + "]"); i, m = i - 3, m - 1
        else:
            out.append("[" + lp.to_latin([int(sym[0])]) + "]"); break
    return score, "".join(reversed(out)), lo + m


def garble(plain, key, rng, q_null=0.08, q_skip=0.03):
    """Encrypt with nulls and key skips."""
    out = []; j = 0
    for p in plain:
        while rng.random() < q_null:
            out.append(int(rng.integers(0, N)))
        if rng.random() < q_skip:
            j += 1
        out.append(int((p + key[j]) % N)); j += 1
    return np.array(out)


if __name__ == "__main__":
    part = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    parts = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    NR = int(sys.argv[3]) if len(sys.argv) > 3 else 120
    t0 = time.time()
    import shift_sweep as ss
    import shift_sweep3 as s3
    funcs, _ = s3.build()
    streams = dict(ss.STREAMS); streams.update(funcs)
    streams = {k: (np.asarray(v)[:20400] % N).astype(np.int64) for k, v in streams.items() if len(v) >= 3000}
    names = sorted(streams)
    print(f"{len(names)} streams, first {NR} runes of every section, runes and differences  [{time.time() - t0:.0f}s]"); sys.stdout.flush()
    rng = np.random.default_rng(99)
    wins = []
    for k in (7, 8, 9, 11, 12, 13, 14, 15):
        c = np.array(lp.idx(S[k])[:NR + 1], dtype=np.int64)
        wins.append((f"sec {k} runes", c[:NR])); wins.append((f"sec {k} differences", (c[1:] - c[:-1]) % N))
    if part == 0:
        eng = np.array(english_corpus(9000)[4000:4000 + NR])
        key = streams["primes"] if "primes" in streams else streams[names[0]]
        g = garble(eng, key[777:], rng)[:NR]
        sc = dp(g, key)
        s2, txt, _ = trace(g, key, sc[1], sc[2], sc[3], sc[4])
        print(f"control (English, 8 % nulls, 3 % key skips, key from offset 777): {sc[0]:.1f}, ends at key index {sc[1]}\n   {txt}")
        clean = (eng + key[777:777 + NR]) % N
        print(f"control without interrupters: {dp(clean, key)[0]:.1f}")
        rk = rng.integers(0, N, 20400)
        print("noise (random key, 20,400 offsets): " + ", ".join(f"{dp(w, rk)[0]:.1f}" for _, w in wins[:4])); sys.stdout.flush()
    best = {w: (-1e9, "") for w, _ in wins}
    for j, nm in enumerate(names):
        if j % parts != part:
            continue
        K = streams[nm]
        if np.bincount(K, minlength=N).max() > 0.12 * len(K):
            continue
        for w, sym in wins:
            sc = dp(sym, K)
            if sc[0] > best[w][0]:
                best[w] = (sc[0], f"{nm} end {sc[1]} t={sc[2]} c{sc[3]:+d} s{sc[4]:+d}")
                if sc[0] > -372:
                    s2, txt, m = trace(sym, K, sc[1], sc[2], sc[3], sc[4])
                    print(f"   candidate {w}: {sc[0]:.1f} {nm} end {sc[1]} t={sc[2]} c{sc[3]:+d} s{sc[4]:+d}: {txt}")
        print(f"  {nm} done, best so far {max(best.values())[0]:.1f}  [{time.time() - t0:.0f}s]"); sys.stdout.flush()
    print("\nBest per window:")
    for w, _ in wins:
        print(f"  {w:22s}: {best[w][0]:7.1f}  {best[w][1]}")
