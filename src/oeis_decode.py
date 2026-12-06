"""OEIS decode sweep: every OEIS sequence with >= 24 terms as an additive key at the start of every
unsolved section (and every page start), scored with a rune bigram model trained on Emerson
(rune spelling + letter spelling mixed, so both spellings score as English).
Shapes (f = a, a-1, a+1, phi(a), prime(a)):  p = c - f,  p = c + f,  p = f - c.
Key index runs from the window start (offsets 0..10 into the sequence).
Views: 'rune' (c = cipher rune; the section-start windows also allow the F rule: a cipher F may be
a plaintext F that consumes no key element, up to 3 times, exact dynamic programme) and 'step'
(c = c_i - c_(i-1) mod 29).
Score: z = (sum of bigram log-probs - (L-1) mu) / (sqrt(L-1) sd), mu/sd of a uniformly random
rune pair; L = min(100 (sections) or 60 (pages), terms - offset), L >= 20.
Key windows with < 8 distinct values or one value > 30 % are skipped (degenerate keys).
Controls: section 16 (must be found by A000040 / primes-1), planted English windows (one per
shape, one in the step view, one with F skips, one letter-spelled), and shuffled-cipher null windows.
Usage: oeis_decode.py [threads]"""
import sys, os, time, math
import numpy as np
os.environ.setdefault("NUMBA_NUM_THREADS", sys.argv[1] if len(sys.argv) > 1 else "3")
from numba import njit, prange
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from solved import S
from words2 import word_spans2
from fingerprint import prose_corpus
from bigdict import DICT
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
N = 29
NOFF, WSEC, WPAGE, MINL, D = 11, 100, 60, 20, 3

# ---------------- language model ----------------
_tr = prose_corpus("runes", "train") + prose_corpus("letters", "train")
_A = np.full((N, N), 0.5)
np.add.at(_A, (np.array(_tr[:-1]), np.array(_tr[1:])), 1)
LOGA = np.log(_A / _A.sum(1, keepdims=True))
LM = LOGA.ravel().astype(np.float64)
MU, SD = float(LM.mean()), float(LM.std())

# shapes: (transform, sc, sk, t, label); transform 0 = a, 1 = phi(a), 2 = prime(a)
SHAPES = []
for tr, fl, deltas in ((0, "a", (0, -1, 1)), (1, "phi(a)", (0,)), (2, "prime(a)", (0,))):
    for d in deltas:
        f = fl if d == 0 else f"a{d:+d}"
        SHAPES.append((tr, 1, -1, -d, f"p = c - ({f})"))
        SHAPES.append((tr, 1, 1, d, f"p = c + ({f})"))
        SHAPES.append((tr, -1, 1, d, f"p = ({f}) - c"))
SH = np.array([s[:4] for s in SHAPES], dtype=np.int64)


@njit(parallel=True, cache=True)
def sweep(K, nvalid, cw, isF, dp, SH, noff, minl, LM, mu, sd, D):
    S_ = K.shape[1]
    W = cw.shape[0]
    bz = np.full(S_, -99.0, np.float32); bc = np.full(S_, -1, np.int32); bl = np.zeros(S_, np.int32)
    for s in prange(S_):
        hist = np.zeros(29, np.int64)
        val = np.empty((D + 1, 2)); nval = np.empty((D + 1, 2))
        for sh in range(SH.shape[0]):
            tr = SH[sh, 0]; scs = SH[sh, 1]; sk = SH[sh, 2]; t = SH[sh, 3]
            nv = nvalid[tr, s]
            for off in range(noff):
                L = min(W, nv - off)
                if L < minl:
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
                if not dp:
                    tot = 0.0
                    prev = (scs * cw[0] + sk * K[tr, s, off] + t + 290) % 29
                    for i in range(1, L):
                        p = (scs * cw[i] + sk * K[tr, s, off + i] + t + 290) % 29
                        tot += LM[prev * 29 + p]; prev = p
                else:
                    val[:, :] = -1e18
                    val[0, 0] = 0.0
                    if isF[0]:
                        val[1, 1] = 0.0
                    for i in range(1, L):
                        nval[:, :] = -1e18
                        for d in range(D + 1):
                            for f in range(2):
                                vv = val[d, f]
                                if vv < -1e17:
                                    continue
                                if f == 1:
                                    pp = 0
                                else:
                                    pp = (scs * cw[i - 1] + sk * K[tr, s, off + i - 1 - d] + t + 290) % 29
                                p = (scs * cw[i] + sk * K[tr, s, off + i - d] + t + 290) % 29
                                x = vv + LM[pp * 29 + p]
                                if x > nval[d, 0]:
                                    nval[d, 0] = x
                                if isF[i] and d < D:
                                    x = vv + LM[pp * 29]
                                    if x > nval[d + 1, 1]:
                                        nval[d + 1, 1] = x
                        val[:, :] = nval[:, :]
                    tot = -1e18
                    for d in range(D + 1):
                        for f in range(2):
                            if val[d, f] > tot:
                                tot = val[d, f]
                z = (tot - (L - 1) * mu) / (math.sqrt(L - 1.0) * sd)
                if z > bz[s]:
                    bz[s] = z; bc[s] = sh * 64 + off; bl[s] = L
    return bz, bc, bl


def decode(key, cw, isF, dp, sh, off, L):
    """Python replica of the kernel for one candidate; returns plaintext indices (with F skips)."""
    tr, scs, sk, t = SH[sh]
    k = key[tr, off:]
    if not dp:
        return [int((scs * cw[i] + sk * k[i] + t) % N) for i in range(L)], 0
    best = {(0, 0): (0.0, [int((scs * cw[0] + sk * k[0] + t) % N)])}
    if isF[0]:
        best[(1, 1)] = (0.0, [0])
    for i in range(1, L):
        nb = {}
        for (d, f), (v, path) in best.items():
            pp = path[-1]
            p = int((scs * cw[i] + sk * k[i - d] + t) % N)
            for nd, nf, q in ([(d, 0, p)] + ([(d + 1, 1, 0)] if isF[i] and d < D else [])):
                x = v + LM[pp * N + q]
                if (nd, nf) not in nb or x > nb[(nd, nf)][0]:
                    nb[(nd, nf)] = (x, path + [q])
        best = nb
    v, path = max(best.values())
    return path, sum(1 for i in range(L) if isF[i] and path[i] == 0 and i < L)


def words_text(p, spans):
    """Plaintext with the window's word breaks, and the share of runes in dictionary words."""
    out, hit, tot = [], 0, 0
    for a, b in spans:
        if a >= len(p):
            break
        w = tuple(p[a:min(b, len(p))])
        ok = b <= len(p) and w in DICT
        out.append(lp.to_latin(list(w)) + ("" if ok or b <= len(p) else "~"))
        if b <= len(p):
            tot += len(w); hit += len(w) * ok
    return " ".join(out), hit / max(1, tot)


def build_windows(rng, data):
    """(name, kind, cw, isF, dp, spans, wmax, extra)"""
    wins = []
    for k in (7, 8, 9, 11, 12, 13, 14, 15):
        c = np.array(lp.idx(S[k])); sp = word_spans2(S[k])
        wins.append((f"sec {k} start, runes", "real", c[:WSEC], c[:WSEC] == 0, True, sp, None))
        x = (c[1:WSEC + 1] - c[:WSEC]) % N
        wins.append((f"sec {k} start, steps", "real", x, x < 0, False, [(a - 1, b - 1) for a, b in sp], None))
        pos, starts = 0, []
        for pg in S[k].split("%"):
            starts.append(pos); pos += len(lp.idx(pg))
        for st in sorted(set(starts) - {0}):
            if st + WPAGE + 1 > len(c):
                continue
            spp = [(a - st, b - st) for a, b in sp if a >= st]
            wins.append((f"sec {k} page @{st}, runes", "real", c[st:st + WPAGE], c[st:st + WPAGE] == 0, False, spp, None))
            x = (c[st:st + WPAGE] - c[st - 1:st + WPAGE - 1]) % N
            wins.append((f"sec {k} page @{st}, steps", "real", x, x < 0, False, spp, None))
    # control (a): section 16, the solved prime page
    c16 = np.array(lp.idx(S[16]))
    wins.append(("CONTROL sec 16 (An End), runes", "ctrl16", c16, c16 == 0, True, word_spans2(S[16]), None))
    # null windows: shuffled cipher runes
    allc = np.concatenate([lp.idx(S[k]) for k in range(7, 16)])
    for j in range(6):
        c = rng.permutation(allc)[:WSEC + 1]
        if j < 4:
            wins.append((f"NULL shuffled {j}, runes", "null", c[:WSEC], c[:WSEC] == 0, True, [], None))
        else:
            x = (c[1:] - c[:-1]) % N
            wins.append((f"NULL shuffled {j}, steps", "null", x, x < 0, False, [], None))
    # control (b): planted English
    eng_r = np.array(prose_corpus("runes", "test")); eng_l = np.array(prose_corpus("letters", "test"))
    K, nvalid = data["K"], data["nvalid"]
    plan = [(sh, "runes", "rune", False) for sh in range(len(SHAPES))] + [(0, "runes", "step", False), (4, "runes", "step", False),
                                                                          (0, "runes", "Fskip", True), (1, "letters", "rune", False)]
    for j, (sh, spell, view, dp) in enumerate(plan):
        tr, scs, sk, t = SH[sh]
        while True:
            row = int(rng.integers(K.shape[1]))
            if nvalid[tr, row] >= 90 and len(set(K[tr, row, :60])) >= 20:
                break
        off = int(rng.integers(0, NOFF))
        src = eng_r if spell == "runes" else eng_l
        a = int(rng.integers(0, len(src) - 200))
        if view == "Fskip":
            st = a + int(np.nonzero(src[a:] == 0)[0][0]) - 5       # make sure there is a plaintext F early on
            p = src[st:st + WSEC]
        else:
            p = src[a:a + WSEC]
        L = min(WSEC, nvalid[tr, row] - off)
        p = p[:L]; k = K[tr, row, off:off + L].astype(np.int64)
        if view == "Fskip":
            c, j2 = [], 0
            for i in range(L):
                if p[i] == 0:
                    c.append(0)
                else:
                    c.append(int((scs * (p[i] - sk * k[j2] - t)) % N)); j2 += 1
            c = np.array(c); x = c
        else:
            x = (scs * (p - sk * k - t)) % N                    # enciphered symbol (rune or step)
        nm = f"PLANT {SHAPES[sh][4]} ({spell}, {view}) A{data['ids'][row]:06d} off {off}"
        wins.append((nm, "plant", x, x == 0, view == "Fskip", [], (row, sh, off)))
    return wins


def main():
    t0 = time.time()
    z = np.load(os.path.join(ROOT, "oeis_cache.npz"))
    K = np.stack([z["K0"], z["Kphi"], z["Kp"]]).astype(np.int8)
    nvalid = np.stack([(K[i] >= 0).cumprod(1).sum(1) for i in range(3)]).astype(np.int64)
    data = {"K": K, "nvalid": nvalid, "ids": z["ids"], "names": z["names"], "nterms": z["nterms"]}
    Kc = np.where(K < 0, 0, K).astype(np.int64)
    if os.environ.get("OEIS_LIMIT"):
        Kc = Kc[:, :int(os.environ["OEIS_LIMIT"])]; nvalid = nvalid[:, :int(os.environ["OEIS_LIMIT"])]; data["K"] = Kc; data["nvalid"] = nvalid
    rng = np.random.default_rng(29)
    wins = build_windows(rng, data)
    out = open(os.path.join(ROOT, "oeis_decode.txt"), "w", encoding="utf-8")

    def say(s=""):
        print(s); out.write(s + "\n"); out.flush()
    say(f"OEIS decode sweep: {K.shape[1]:,} sequences (>= 24 terms), {len(SHAPES)} shapes, offsets 0-{NOFF - 1}, {len(wins)} windows")
    say(f"LM per-rune noise mu {MU:.3f} sd {SD:.3f}; English test text per rune: {np.mean([LM[a * N + b] for a, b in zip(prose_corpus('runes', 'test')[:3000], prose_corpus('runes', 'test')[1:3001])]):.3f}")
    allres = []; summary = []
    for wi, (name, kind, cw, isF, dp, spans, extra) in enumerate(wins):
        cw = np.asarray(cw, np.int64)
        bz, bc, bl = sweep(Kc, nvalid, cw, np.asarray(isF, np.bool_), dp, SH, NOFF, MINL, LM, MU, SD, D)
        ok = bz > -90
        trials = int(ok.sum())
        order = np.argsort(-bz)[:25]
        q = np.quantile(bz[ok], [0.5, 0.99, 0.9999]) if trials else [0, 0, 0]
        line = f"[{wi:3d}] {name:52s} max z {bz[order[0]]:6.2f}  median {q[0]:5.2f}  99% {q[1]:5.2f}  99.99% {q[2]:5.2f}  rows {trials:,}"
        if extra is not None:
            row, sh, off = extra
            rank = int((bz > bz[row]).sum()) + 1
            line += f"  | planted row z {bz[row]:.2f}, rank {rank}, found shape {SHAPES[bc[row] // 64][4]} off {bc[row] % 64}"
        if kind == "ctrl16":
            for aid in (40, 6093):
                r = int(np.nonzero(data["ids"] == aid)[0][0])
                line += f"  | A{aid:06d} z {bz[r]:.2f} rank {int((bz > bz[r]).sum()) + 1} shape {SHAPES[bc[r] // 64][4]} off {bc[r] % 64}"
        say(line + f"  [{time.time() - t0:.0f}s]")
        summary.append((name, kind, float(bz[order[0]])))
        for r in order:
            allres.append((float(bz[r]), wi, int(r), int(bc[r]), int(bl[r])))
    # top hits on real windows, with decoded text
    nullmax = max(s for n, k, s in summary if k == "null")
    say(f"\nNoise reference: best z over the 6 shuffled-cipher windows {nullmax:.2f} "
        f"(each window = {K.shape[1]:,} sequences x {len(SHAPES)} shapes x {NOFF} offsets)")
    for kind in ("ctrl16", "plant", "real"):
        rows = sorted([r for r in allres if wins[r[1]][1] == kind], reverse=True)
        say(f"\n==== top {'20' if kind == 'real' else '5'} on {kind} windows ====")
        for zz, wi, r, code, L in rows[:20 if kind == "real" else 5]:
            name, _, cw, isF, dp, spans, _ = wins[wi]
            sh, off = code // 64, code % 64
            p, nf = decode(Kc[:, r], np.asarray(cw, np.int64), isF, dp, sh, off, L)
            txt, cov = words_text(p, spans) if spans else (lp.to_latin(p), 0.0)
            say(f"z {zz:6.2f}  {name}  A{data['ids'][r]:06d} [{data['names'][r][:60]}]  {SHAPES[sh][4]} off {off} L {L}"
                f"{' Fskips ' + str(nf) if dp else ''}  dict {cov:.0%}\n        {txt[:200]}")
    say(f"[{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
