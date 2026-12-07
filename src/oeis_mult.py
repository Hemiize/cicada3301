"""OEIS decode sweep in the step domain of the EA lead.
Model: step_i = c_i - c_(i-1) = n(p_i) * f_i^(+-1) * m  (mod 29), runes numbered 1..29 so that EA = 0
is a repeated cipher rune; f = a, a-1, a+1, phi(a), prime(a) of every OEIS sequence a (terms that
are 0 mod 29 are dropped from the key), key offsets 0..10, at every titled start (13 windows of up
to 100 steps, doubles taken out).  In discrete logarithms: a_i = +-y_i +- kappa_i + t (mod 28),
all 28 constants t.  Score: bigram model of English in the same numbering,
z = (sum - (L-1) mu) / (sqrt(L-1) sd).
Controls: a planted window (English through the chain with the primes as key) and the same windows
with their symbols shuffled.
Usage: oeis_mult.py [threads]"""
import sys, os, time, math
import numpy as np
os.environ.setdefault("NUMBA_NUM_THREADS", sys.argv[1] if len(sys.argv) > 1 else "6")
from numba import njit, prange
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from solved import S
from fingerprint import prose_corpus
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
N = 29; M = 28; NOFF = 11; W = 100; MINL = 30
DLOG = np.zeros(N, dtype=np.int64); _v = 1
for _e in range(28):
    DLOG[_v] = _e; _v = _v * 2 % N
STARTS = [(7, 0), (8, 0), (8, 119), (8, 812), (9, 0), (11, 0), (12, 0), (13, 0), (13, 1433), (14, 0), (14, 1468), (15, 0), (15, 3008)]

_c = np.array(prose_corpus("runes", "train"), dtype=np.int64); _c = _c[_c != 28]; _a = DLOG[_c + 1]
_A = np.full((M, M), 0.5); np.add.at(_A, (_a[:-1], _a[1:]), 1)
LOGA = np.log(_A / _A.sum(1, keepdims=True))
MU, SD = float(LOGA.mean()), float(LOGA.std())
LMT = np.zeros((M, M, M))
_i = np.arange(M)
for _t in range(M):
    LMT[_t] = LOGA[np.ix_((_i + _t) % M, (_i + _t) % M)]
LMT = LMT.ravel()
INV = np.zeros(M, dtype=np.int64); INV[DLOG[np.arange(1, 29)]] = np.arange(28)


@njit(parallel=True, cache=True)
def sweep(KM, nv, y, noff, minl, LMT, mu, sd):
    V, S_, T = KM.shape; Wn = y.shape[0]
    bz = np.full(S_, -99.0, np.float32); bc = np.full(S_, -1, np.int32); bl = np.zeros(S_, np.int32)
    for s in prange(S_):
        hist = np.zeros(28, np.int64); q = np.zeros(Wn, np.int64)
        for v in range(V):
            n = nv[v, s]
            for off in range(noff):
                L = min(Wn, n - off)
                if L < minl:
                    break
                hist[:] = 0
                for i in range(L):
                    hist[KM[v, s, off + i]] += 1
                nd = 0; mx = 0
                for u in range(28):
                    if hist[u] > 0:
                        nd += 1
                    if hist[u] > mx:
                        mx = hist[u]
                if nd < 8 or mx > 0.3 * L:
                    continue
                for sg in range(4):
                    cs = 1 if sg < 2 else -1; sk = 1 if sg % 2 == 0 else -1
                    for i in range(L):
                        q[i] = (cs * y[i] + sk * KM[v, s, off + i] + 56) % 28
                    for t in range(28):
                        base = t * 784; tot = 0.0
                        for i in range(1, L):
                            tot += LMT[base + q[i - 1] * 28 + q[i]]
                        z = (tot - (L - 1) * mu) / (math.sqrt(L - 1.0) * sd)
                        if z > bz[s]:
                            bz[s] = z; bc[s] = ((v * 16 + off) * 4 + sg) * 32 + t; bl[s] = L
    return bz, bc, bl


VAR = ["a", "a-1", "a+1", "phi(a)", "prime(a)"]


def compact(K):
    """K: (S, T) values mod 29 with -1 for missing -> dlog of the non-zero terms, packed to the left; count"""
    S_, T = K.shape; out = np.zeros((S_, T), dtype=np.int8); valid = (K >= 0).cumprod(1).astype(bool); ok = valid & (K > 0)
    order = np.argsort(~ok, axis=1, kind="stable")
    Ks = np.take_along_axis(np.where(ok, K, 1), order, axis=1)
    out[:] = DLOG[Ks.astype(np.int64)]
    return out, ok.sum(1).astype(np.int64)


def decode(KM, y, s, code, L):
    t = code % 32; r = code // 32; sg = r % 4; r //= 4; off = r % 16; v = r // 16
    cs = 1 if sg < 2 else -1; sk = 1 if sg % 2 == 0 else -1
    q = (cs * y[:L] + sk * KM[v, s, off:off + L].astype(np.int64) + t) % M
    return f"{VAR[v]} off {off} {'+' if cs > 0 else '-'}y {'+' if sk > 0 else '-'}k t={t}", "".join(lp.LAT[int(INV[x])] for x in q)


if __name__ == "__main__":
    t0 = time.time(); rng = np.random.default_rng(31)
    z = np.load(os.path.join(ROOT, "oeis_cache.npz"))
    K0 = z["K0"].astype(np.int64); ids = z["ids"]; names = z["names"]
    lim = int(os.environ.get("OEIS_LIMIT", "0"))
    if lim:
        K0 = K0[:lim]
    miss = K0 < 0
    parts = []
    for nm, K in (("a", K0), ("a-1", np.where(miss, -1, (K0 - 1) % N)), ("a+1", np.where(miss, -1, (K0 + 1) % N)), ("phi(a)", z["Kphi"].astype(np.int64)[:len(K0)]), ("prime(a)", z["Kp"].astype(np.int64)[:len(K0)])):
        parts.append(compact(K))
    KM = np.stack([p[0] for p in parts]); nv = np.stack([p[1] for p in parts])
    print(f"{KM.shape[1]} sequences, {len(VAR)} key forms; sequences with 30 or more usable terms: {int((nv[0] >= MINL).sum())}  [{time.time() - t0:.0f}s]", flush=True)
    wins = []
    for k, a in STARTS:
        r = np.array(lp.idx(S[k]), dtype=np.int64)[max(a - 1, 0):a + W + 40]; st = (r[1:] - r[:-1]) % N
        wins.append((f"sec {k} from {a}", DLOG[st[st > 0][:W]]))
    # planted control: English through the chain, key = primes (A000040) from offset 3
    row = int(np.flatnonzero(ids == 40)[0]); kap = KM[0, row, 3:3 + W].astype(np.int64)
    eng = np.array(prose_corpus("runes", "test")[3000:3000 + 140], dtype=np.int64); eng = eng[eng != 28][:len(kap)]
    wins.append(("PLANT (primes A000040 off 3)", (DLOG[eng + 1] + kap[:len(eng)] + 5) % M))
    nulls = [(f"NULL {nm}", rng.permutation(y)) for nm, y in wins[:len(STARTS)]]
    res = {}
    for nm, y in wins + nulls:
        bz, bc, bl = sweep(KM, nv, np.ascontiguousarray(y), NOFF, MINL, LMT, MU, SD)
        o = np.argsort(-bz)[:5]; res[nm] = [(float(bz[s]), int(s), int(bc[s]), int(bl[s])) for s in o]
        zz, s, code, L = res[nm][0]; lab, txt = decode(KM, y, s, code, L)
        print(f"{nm:30s} best z {zz:5.2f}  A{ids[s]:06d} {lab} L={L}: {txt[:90]}   [{time.time() - t0:.0f}s]", flush=True)
    real = [res[nm][0][0] for nm, _ in wins[:len(STARTS)]]; nul = [res[nm][0][0] for nm, _ in nulls]
    print(f"\nreal windows: best z {max(real):.2f} (mean of the 13 window maxima {np.mean(real):.2f}); shuffled windows: best {max(nul):.2f} (mean {np.mean(nul):.2f}); planted control {res['PLANT (primes A000040 off 3)'][0][0]:.2f}")
    print(f"[{time.time() - t0:.0f}s]")
