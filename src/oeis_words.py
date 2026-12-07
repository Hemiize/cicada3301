"""One OEIS term per cipher word: all runes of word w are shifted by the same key value from a_w
(shapes as in oeis_decode.py: p = c - f, c + f, f - c; f = a, a-1, a+1, phi(a), prime(a)),
key index = word number from the section start (offsets 0..10), first up to 60 words of each
unsolved section.  Score: summed length of the decoded words that are dictionary words
(bigdict.DICT in rune spelling plus Emerson words in letter spelling), words of 3+ runes only;
z against the exact mean/variance under a uniformly random key value per word.
Controls: planted English words (Emerson test part, on the real word lengths of the window) under
every shape with a random sequence; shuffled-cipher null windows.
Usage: oeis_words.py [threads]"""
import sys, os, time, math
import numpy as np
os.environ.setdefault("NUMBA_NUM_THREADS", sys.argv[1] if len(sys.argv) > 1 else "3")
from numba import njit, prange
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from solved import S
from words2 import word_spans2, text_words, plain_spell, rune_spell
from bigdict import DICT
import oeis_decode as OD
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
N = 29
NOFF, NW, MINW, MINLEN = 11, 60, 20, 3
SH, SHAPES = OD.SH, OD.SHAPES

_emer = text_words(os.path.join(ROOT, "data", "texts", "emerson_essays1.txt"))
DICT2 = set(DICT)
for w in set(_emer):
    try:
        DICT2.add(tuple(plain_spell(w)))
    except ValueError:
        pass


def tables(words):
    """H[fam, w, v] = len(word) if (fam * c + v) is a dictionary word (fam 0: +c, 1: -c)."""
    H = np.zeros((2, len(words), N))
    for wi, w in enumerate(words):
        if len(w) < MINLEN:
            continue
        for fam, s in ((0, 1), (1, -1)):
            for v in range(N):
                if tuple(int(x) for x in (s * w + v) % N) in DICT2:
                    H[fam, wi, v] = len(w)
    return H


@njit(parallel=True, cache=True)
def sweep(K, nvalid, H, SH, noff, minw):
    S_ = K.shape[1]; W = H.shape[1]
    bz = np.full(S_, -99.0, np.float32); bc = np.full(S_, -1, np.int32); bl = np.zeros(S_, np.int32)
    # per-word mean / variance under a random key value
    mu = np.zeros((2, W)); var = np.zeros((2, W))
    for fam in range(2):
        for w in range(W):
            m = 0.0; q = 0.0
            for v in range(29):
                m += H[fam, w, v]; q += H[fam, w, v] ** 2
            m /= 29; mu[fam, w] = m; var[fam, w] = q / 29 - m * m
    for s in prange(S_):
        hist = np.zeros(29, np.int64)
        for sh in range(SH.shape[0]):
            tr = SH[sh, 0]; scs = SH[sh, 1]; sk = SH[sh, 2]; t = SH[sh, 3]
            fam = 0 if scs == 1 else 1
            nv = nvalid[tr, s]
            for off in range(noff):
                L = min(W, nv - off)
                if L < minw:
                    break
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
                tot = 0.0; m = 0.0; vv = 0.0
                for i in range(L):
                    v = (sk * K[tr, s, off + i] + t + 290) % 29
                    tot += H[fam, i, v]; m += mu[fam, i]; vv += var[fam, i]
                z = (tot - m) / math.sqrt(max(vv, 1e-9))
                if z > bz[s]:
                    bz[s] = z; bc[s] = sh * 64 + off; bl[s] = L
    return bz, bc, bl


def main():
    t0 = time.time()
    z = np.load(os.path.join(ROOT, "oeis_cache.npz"))
    K = np.stack([z["K0"], z["Kphi"], z["Kp"]]).astype(np.int8)
    nvalid = np.stack([(K[i] >= 0).cumprod(1).sum(1) for i in range(3)]).astype(np.int64)
    Kc = np.where(K < 0, 0, K).astype(np.int64)
    ids, names = z["ids"], z["names"]
    rng = np.random.default_rng(31)
    wins = []
    for k in (7, 8, 9, 11, 12, 13, 14, 15):
        c = np.array(lp.idx(S[k])); sp = word_spans2(S[k])[:NW]
        wins.append((f"sec {k} first {len(sp)} words", "real", [c[a:b] for a, b in sp], None))
    allc = np.concatenate([lp.idx(S[k]) for k in range(7, 16)])
    sp = word_spans2(S[15])[:NW]
    for j in range(4):
        c = rng.permutation(allc)
        wins.append((f"NULL shuffled {j}", "null", [c[a:b] for a, b in sp], None))
    # planted controls: English words of the test part of Emerson, a random sequence, each shape
    ew = [np.array(rune_spell(w)) for w in _emer[int(len(_emer) * 0.9):]]
    ew = [w for w in ew if len(w)]
    for sh in range(len(SHAPES)):
        tr, scs, sk, t = SH[sh]
        while True:
            row = int(rng.integers(Kc.shape[1]))
            if nvalid[tr, row] >= 75 and len(set(Kc[tr, row, :60])) >= 20:
                break
        off = int(rng.integers(0, NOFF)); a = int(rng.integers(0, len(ew) - 100))
        pw = ew[a:a + NW]
        cw = [(scs * (w - sk * Kc[tr, row, off + i] - t)) % N for i, w in enumerate(pw)]
        wins.append((f"PLANT {SHAPES[sh][4]} A{ids[row]:06d} off {off}", "plant", cw, (row, sh, off)))
    out = open(os.path.join(ROOT, "oeis_words.txt"), "w", encoding="utf-8")

    def say(s=""):
        print(s); out.write(s + "\n"); out.flush()
    say(f"OEIS one-term-per-word sweep: {Kc.shape[1]:,} sequences, {len(SHAPES)} shapes, offsets 0-{NOFF - 1}, {len(wins)} windows; "
        f"score = letters in dictionary words (>= {MINLEN} runes), z vs random key")
    allres = []; summ = []
    for wi, (name, kind, cw, extra) in enumerate(wins):
        H = tables(cw)
        bz, bc, bl = sweep(Kc, nvalid, H, SH, NOFF, MINW)
        ok = bz > -90; order = np.argsort(-bz)[:25]
        q = np.quantile(bz[ok], [0.5, 0.99, 0.9999])
        line = f"[{wi:2d}] {name:44s} max z {bz[order[0]]:6.2f}  median {q[0]:5.2f}  99% {q[1]:5.2f}  99.99% {q[2]:5.2f}"
        if extra:
            row = extra[0]
            line += f"  | planted z {bz[row]:.2f} rank {int((bz > bz[row]).sum()) + 1}"
        say(line + f"  [{time.time() - t0:.0f}s]")
        summ.append((kind, float(bz[order[0]])))
        for r in order:
            allres.append((float(bz[r]), wi, int(r), int(bc[r]), int(bl[r])))
    say(f"\nNoise reference: best z over shuffled windows {max(s for k, s in summ if k == 'null'):.2f}")
    for kind in ("plant", "real"):
        rows = sorted([r for r in allres if wins[r[1]][1] == kind], reverse=True)[:20 if kind == "real" else 3]
        say(f"\n==== top on {kind} windows ====")
        for zz, wi, r, code, L in rows:
            name, _, cw, _ = wins[wi]
            sh, off = code // 64, code % 64
            tr, scs, sk, t = SH[sh]
            dec = []
            for i in range(L):
                p = (scs * cw[i] + sk * Kc[tr, r, off + i] + t) % N
                dec.append(lp.to_latin(list(p)) + ("*" if tuple(int(x) for x in p) in DICT2 and len(p) >= MINLEN else ""))
            say(f"z {zz:6.2f}  {name}  A{ids[r]:06d} [{names[r][:60]}]  {SHAPES[sh][4]} off {off} words {L}\n        {' '.join(dec)[:220]}")
    say(f"[{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
