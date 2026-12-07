"""Null-tolerant OEIS decode: the cipher may carry inserted null runes (about 10 %) that consume no
key element.  Exact dynamic programme over the first 60 runes of every unsolved section start:
state = (nulls so far d <= 6, nulls immediately before g <= 2); a real rune gives
p = sc*c + sk*f(a_(off+i-d)) + t and scores log P(p | previous real p) + log(1-q); a null scores
log(q/29).  Same 15 shapes as oeis_decode.py, offsets 0-3, sequences with >= 64 terms.
Controls: planted English with 10 % nulls (several shapes), section 16, shuffled-cipher nulls.
Usage: oeis_nulldp.py [threads]"""
import sys, os, time, math
import numpy as np
os.environ.setdefault("NUMBA_NUM_THREADS", sys.argv[1] if len(sys.argv) > 1 else "3")
from numba import njit, prange
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from solved import S
from fingerprint import prose_corpus
import oeis_decode as OD
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
N = 29
W, NOFF, DMAX, GMAX, Q = 60, 4, 6, 2, 0.10
LNULL, LREAL = math.log(Q / N), math.log(1 - Q)


@njit(parallel=True, cache=True)
def sweep(K, nvalid, cw, SH, noff, LM, mu, sd, DMAX, GMAX, LNULL, LREAL):
    S_ = K.shape[1]; L = cw.shape[0]
    bz = np.full(S_, -99.0, np.float32); bc = np.full(S_, -1, np.int32)
    for s in prange(S_):
        val = np.empty((DMAX + 1, GMAX + 1)); nv_ = np.empty((DMAX + 1, GMAX + 1))
        hist = np.zeros(29, np.int64)
        for sh in range(SH.shape[0]):
            tr = SH[sh, 0]; scs = SH[sh, 1]; sk = SH[sh, 2]; t = SH[sh, 3]
            if nvalid[tr, s] < L + noff:
                continue
            for off in range(noff):
                hist[:] = 0
                for i in range(L):
                    hist[K[tr, s, off + i]] += 1
                nd = 0; mx = 0
                for v in range(29):
                    if hist[v] > 0:
                        nd += 1
                    if hist[v] > mx:
                        mx = hist[v]
                if nd < 8 or mx > 0.3 * L:
                    continue
                val[:, :] = -1e18
                val[0, 0] = LREAL          # rune 0 real (no bigram yet)
                val[1, 1] = LNULL          # rune 0 null
                for i in range(1, L):
                    nv_[:, :] = -1e18
                    for d in range(DMAX + 1):
                        for g in range(GMAX + 1):
                            vv = val[d, g]
                            if vv < -1e17:
                                continue
                            # previous real rune at position j = i - 1 - g with d - g nulls before it
                            j = i - 1 - g
                            if j >= 0:
                                pp = (scs * cw[j] + sk * K[tr, s, off + j - (d - g)] + t + 290) % 29
                            else:
                                pp = -1
                            # rune i real
                            p = (scs * cw[i] + sk * K[tr, s, off + i - d] + t + 290) % 29
                            x = vv + LREAL + (LM[pp * 29 + p] if pp >= 0 else 0.0)
                            if x > nv_[d, 0]:
                                nv_[d, 0] = x
                            # rune i null
                            if d < DMAX and g < GMAX:
                                x = vv + LNULL
                                if x > nv_[d + 1, g + 1]:
                                    nv_[d + 1, g + 1] = x
                    val[:, :] = nv_[:, :]
                tot = -1e18
                for d in range(DMAX + 1):
                    for g in range(GMAX + 1):
                        if val[d, g] > tot:
                            tot = val[d, g]
                z = (tot - (L - 1) * (mu + LREAL)) / (math.sqrt(L - 1.0) * sd)
                if z > bz[s]:
                    bz[s] = z; bc[s] = sh * 64 + off
    return bz, bc


def main():
    t0 = time.time()
    z = np.load(os.path.join(ROOT, "oeis_cache.npz"))
    K = np.stack([z["K0"], z["Kphi"], z["Kp"]]).astype(np.int8)
    nvalid = np.stack([(K[i] >= 0).cumprod(1).sum(1) for i in range(3)]).astype(np.int64)
    Kc = np.where(K < 0, 0, K).astype(np.int64)
    ids, names = z["ids"], z["names"]
    rng = np.random.default_rng(43)
    wins = []
    for k in (7, 8, 9, 11, 12, 13, 14, 15):
        wins.append((f"sec {k} start", "real", np.array(lp.idx(S[k]))[:W], None))
    wins.append(("CONTROL sec 16", "ctrl", np.array(lp.idx(S[16]))[:W], None))
    allc = np.concatenate([lp.idx(S[k]) for k in range(7, 16)])
    for j in range(4):
        wins.append((f"NULL shuffled {j}", "null", rng.permutation(allc)[:W], None))
    eng = np.array(prose_corpus("runes", "test"))
    for sh in (0, 1, 2, 3, 9, 12):
        tr, scs, sk, t = OD.SH[sh]
        while True:
            row = int(rng.integers(Kc.shape[1]))
            if nvalid[tr, row] >= 90 and len(set(Kc[tr, row, :60])) >= 20:
                break
        off = int(rng.integers(0, NOFF)); a = int(rng.integers(0, len(eng) - 200))
        c, j = [], 0
        while len(c) < W:
            if len(c) > 0 and rng.random() < Q:
                c.append(int(rng.integers(N)))
            else:
                c.append(int((scs * (eng[a + j] - sk * Kc[tr, row, off + j] - t)) % N)); j += 1
        wins.append((f"PLANT {OD.SHAPES[sh][4]} A{ids[row]:06d} off {off}, 10 % nulls", "plant", np.array(c), row))
    out = open(os.path.join(ROOT, "oeis_nulldp.txt"), "w", encoding="utf-8")

    def say(s=""):
        print(s); out.write(s + "\n"); out.flush()
    say(f"Null-tolerant OEIS decode: sequences with >= {W + NOFF} terms, {len(OD.SHAPES)} shapes, offsets 0-{NOFF - 1}, "
        f"first {W} runes, up to {DMAX} nulls (q = {Q}), {len(wins)} windows")
    tops = []
    for name, kind, cw, row in wins:
        bz, bc = sweep(Kc, nvalid, cw.astype(np.int64), OD.SH, NOFF, OD.LM, OD.MU, OD.SD, DMAX, GMAX, LNULL, LREAL)
        ok = bz > -90; o = np.argsort(-bz)[:5]
        line = f"{name:52s} max z {bz[o[0]]:6.2f}  99.99% {np.quantile(bz[ok], 0.9999):5.2f}  rows {int(ok.sum()):,}"
        if row is not None:
            line += f"  | planted z {bz[row]:.2f} rank {int((bz > bz[row]).sum()) + 1}"
        say(line + f"  [{time.time() - t0:.0f}s]")
        for r in o[:3]:
            tops.append((float(bz[r]), name, kind, int(r), int(bc[r])))
    say("\nTop candidates (key and shape; text not re-traced here):")
    for zz, name, kind, r, code in sorted([x for x in tops if x[2] in ("real", "ctrl")], reverse=True)[:12]:
        say(f"z {zz:6.2f}  {name}  A{ids[r]:06d} [{names[r][:60]}]  {OD.SHAPES[code // 64][4]} off {code % 64}")
    say(f"[{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
