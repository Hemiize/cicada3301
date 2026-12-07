"""OEIS decode sweep for the two remaining key forms of the EA lead, which need the terms mod 28:
  'exponent'  step = n(p) * g^(+-f) * m (mod 29)      ->  dlog step = dlog n(p) +- f + t (mod 28)
  'add28'     step - 1 = p +- f + t (mod 28), runes numbered 0..27, EA written as a repeat
f = a, phi(a), prime(a) of every OEIS sequence (a - 1 and a + 1 are covered by the constant t),
key offsets 0..10, 13 titled starts, up to 100 steps, doubles taken out.
The terms are parsed from the downloaded 'stripped' file (untrusted data, parsed as integers only).
Usage: oeis_step28.py [threads]"""
import sys, os, gzip, time
import numpy as np
os.environ.setdefault("NUMBA_NUM_THREADS", sys.argv[1] if len(sys.argv) > 1 else "6")
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import oeis_mult as Q
import oeis_load as OL
import lp
from solved import S
from fingerprint import prose_corpus
N = 29; M = 28
LIM = 20_000_000


def load28():
    phi = OL.phi_sieve(LIM); isp = phi == np.arange(LIM + 1) - 1; isp[:2] = False; primes = np.nonzero(isp)[0]
    phi28 = (phi % M).astype(np.int8); pr28 = (primes % M).astype(np.int8); npr = len(primes)
    ids = []; K0 = []; Kphi = []; Kp = []
    with gzip.open(OL.SRC, "rt", encoding="latin-1") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            a, _, rest = line.partition(" ")
            t = [x for x in rest.strip().strip(",").split(",") if x]
            if len(t) < OL.MINT:
                continue
            try:
                v = [int(x) for x in t[:OL.LMAX]]
            except ValueError:
                continue
            r0 = np.full(OL.LMAX, -1, np.int8); r1 = r0.copy(); r2 = r0.copy(); ok1 = ok2 = True
            for i, x in enumerate(v):
                r0[i] = x % M
                if ok1 and 1 <= x <= LIM:
                    r1[i] = phi28[x]
                else:
                    ok1 = False
                if ok2 and 1 <= x <= npr:
                    r2[i] = pr28[x - 1]
                else:
                    ok2 = False
            ids.append(int(a[1:])); K0.append(r0); Kphi.append(r1); Kp.append(r2)
    return np.array(ids), np.stack([np.array(K0), np.array(Kphi), np.array(Kp)])


VAR = ["a", "phi(a)", "prime(a)"]


def decode(KM, y, s, code, L, names):
    t = code % 32; r = code // 32; sg = r % 4; r //= 4; off = r % 16; v = r // 16
    cs = 1 if sg < 2 else -1; sk = 1 if sg % 2 == 0 else -1
    q = (cs * y[:L] + sk * KM[v, s, off:off + L].astype(np.int64) + t) % M
    return f"{VAR[v]} off {off} {'+' if cs > 0 else '-'}y {'+' if sk > 0 else '-'}k t={t}", "".join(names[int(x)] for x in q)


if __name__ == "__main__":
    t0 = time.time(); rng = np.random.default_rng(37)
    ids, K = load28(); nv = np.stack([(K[i] >= 0).cumprod(1).sum(1) for i in range(3)]).astype(np.int64)
    KM = np.where(K < 0, 0, K).astype(np.int8)
    print(f"{len(ids)} sequences parsed, terms mod 28; with 30 or more terms: {int((nv[0] >= Q.MINL).sum())}  [{time.time() - t0:.0f}s]", flush=True)
    c = np.array(prose_corpus("runes", "train"), dtype=np.int64); c = c[c != 28]
    A = np.full((M, M), 0.5); np.add.at(A, (c[:-1], c[1:]), 1); LA = np.log(A / A.sum(1, keepdims=True)); i_ = np.arange(M)
    LMT_A = np.stack([LA[np.ix_((i_ + t) % M, (i_ + t) % M)] for t in range(M)]).ravel()
    models = {"exponent": (Q.LMT, Q.MU, Q.SD, [lp.LAT[int(Q.INV[a])] for a in range(M)]), "add28": (LMT_A, float(LA.mean()), float(LA.std()), [lp.LAT[a] for a in range(M)])}
    row = int(np.flatnonzero(ids == 40)[0]); kp = KM[0, row, 3:3 + 100].astype(np.int64)[:int(nv[0, row]) - 3]
    eng = np.array(prose_corpus("runes", "test")[3000:3000 + 140], dtype=np.int64); eng = eng[eng != 28][:len(kp)]
    for mname, (LMT, mu, sd, names) in models.items():
        wins = []
        for k, a in Q.STARTS:
            r = np.array(lp.idx(S[k]), dtype=np.int64)[max(a - 1, 0):a + Q.W + 40]; st = (r[1:] - r[:-1]) % N; st = st[st > 0][:Q.W]
            wins.append((f"sec {k} from {a}", Q.DLOG[st] if mname == "exponent" else st - 1))
        plain = Q.DLOG[eng + 1] if mname == "exponent" else eng
        wins.append(("PLANT (primes A000040 off 3)", (plain + kp[:len(eng)] + 5) % M))
        nulls = [(f"NULL {nm}", rng.permutation(y)) for nm, y in wins[:len(Q.STARTS)]]
        res = {}
        print(f"--- model {mname}", flush=True)
        for nm, y in wins + nulls:
            bz, bc, bl = Q.sweep(KM, nv, np.ascontiguousarray(y.astype(np.int64)), Q.NOFF, Q.MINL, LMT, mu, sd)
            s = int(np.argmax(bz)); res[nm] = float(bz[s]); lab, txt = decode(KM, y, s, int(bc[s]), int(bl[s]), names)
            print(f"{nm:30s} best z {bz[s]:5.2f}  A{ids[s]:06d} {lab} L={int(bl[s])}: {txt[:90]}   [{time.time() - t0:.0f}s]", flush=True)
        real = [res[nm] for nm, _ in wins[:len(Q.STARTS)]]; nul = [res[nm] for nm, _ in nulls]
        print(f"model {mname}: real windows best z {max(real):.2f} (mean of the window maxima {np.mean(real):.2f}); shuffled windows best {max(nul):.2f} (mean {np.mean(nul):.2f}); planted control {res['PLANT (primes A000040 off 3)']:.2f}", flush=True)
    print(f"[{time.time() - t0:.0f}s]")
