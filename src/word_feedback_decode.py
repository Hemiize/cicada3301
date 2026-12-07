"""Word-level feedback ciphers, tested by direct decryption ("their numbers are the direction").
The key state S changes only at word breaks:  S_(k+1) = S_k + g(word k),  g = Gematria number of
the plaintext word (sequential decryption) or of the cipher word (key stream follows from the
cipher), in four numberings (index, index+1, prime, prime-1), or the word length, or 1.
Key for place j of a word = f(X) mod 29 with
   X = S + j            (the stream runs on inside the word)
   X = S + (j mod 5)    (five-cycle, fits the five-apart echo)
   X = S * (j mod 5 + 1)
f = the functions of expr_sweep.U plus x itself.  plaintext = +-c +- key + t.
Start value S_0 = 0..399 (plaintext state) or 0..2999 (cipher state).
Tested on the first 120 runes of the segment openings (segments shorter than that are left out).  Score = bigram log-likelihood
(English about -300, noise about -390).  Besides the single best decodes the script reports the
best configuration summed over all segments (same f, law, sign, shift; S_0 free per segment and
S_0 equal for all segments)."""
import sys, os, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
_argv = sys.argv; sys.argv = ["x"]
import expr_sweep as e
import interrupt_dp as q
sys.argv = _argv
sys.stdout.reconfigure(encoding="utf-8")
import lp
import cumsum_key as CK
from fingerprint import english_corpus
N = 29; NR = 120
PR = np.array(lp.PRIME, dtype=np.int64)
LOGA = q._LOGA.astype(np.float32); LOGU = q._LOGU.astype(np.float32)
WTS = {"index": np.arange(N), "index+1": np.arange(N) + 1, "prime": PR, "prime-1": PR - 1}
GS = list(WTS) + ["length", "one"]
LAWS = ["S+j", "S+j%5", "S*(j%5+1)"]
AP, AC = 400, 3000
XMAX = 5 * (AC + (NR + 20) * 110) + 50
xs = np.arange(XMAX, dtype=np.int64)
FT = {"x": xs % N}
for fn in e.U:
    try:
        v, ok = e.apply(fn, np.maximum(xs, 2))
        FT[fn] = (np.asarray(v) % N).astype(np.int64)
    except Exception as ex:
        print("skip", fn, ex)
FN = sorted(FT)
FTAB = np.stack([FT[f] for f in FN])
SIGNS = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
STARTS = [(7, 0), (8, 0), (8, 119), (8, 812), (9, 0), (10, 0), (11, 0), (12, 0), (13, 0), (13, 1433), (14, 0), (14, 1468), (15, 0), (15, 3008)]


def law_index(St, j, law):
    if law == "S+j": return St + j
    if law == "S+j%5": return St + j % 5
    return St * (j % 5 + 1)


def plain_state(sym, pl, S0s, g, law):
    """sym: cipher runes, pl: place in word.  Returns scores (F, A, 4, 29) and plaintexts."""
    F = len(FN); A = len(S0s)
    St = np.broadcast_to(np.asarray(S0s, dtype=np.int64)[None, :, None, None], (F, A, 4, N)).copy()
    acc = np.zeros_like(St)
    cs = np.array([s[0] for s in SIGNS])[None, None, :, None]; sg = np.array([s[1] for s in SIGNS])[None, None, :, None]
    t = np.arange(N)[None, None, None, :]
    fi = np.arange(F)[:, None, None, None]
    score = np.zeros((F, A, 4, N), np.float32); prev = None
    out = np.zeros((len(sym), F, A, 4, N), np.int8)
    for i, c in enumerate(sym):
        if pl[i] == 0 and i > 0:
            St = St + acc; acc = np.zeros_like(St)
        k = FTAB[fi, law_index(St, int(pl[i]), law)]
        p = (cs * int(c) + sg * k + t) % N
        score += LOGU[p] if prev is None else LOGA[prev, p]
        prev = p; out[i] = p
        acc = acc + (WTS[g][p] if g in WTS else 1) if g != "one" else (acc if pl[i] else acc + 1)
    return score, out


def cipher_keys(sym, pl, S0s, g, law):
    """Key stream (F, A, n) when the state follows the cipher words."""
    n = len(sym); tot = np.zeros(n, dtype=np.int64); s = 0; acc = 0
    for i in range(n):
        if pl[i] == 0 and i > 0:
            s += acc; acc = 0
        tot[i] = s
        acc += int(WTS[g][sym[i]]) if g in WTS else (1 if g == "length" or pl[i] == 0 else 0)
    X = law_index(np.asarray(S0s, dtype=np.int64)[:, None] + tot[None, :], pl[None, :], law)
    return FTAB[:, X]


def cipher_state(sym, pl, S0s, g, law):
    K = cipher_keys(sym, pl, S0s, g, law)
    best = np.zeros((len(FN), len(S0s), 4, N), np.float32)
    for si, (cs, sg) in enumerate(SIGNS):
        base = (cs * sym[None, None, :] + sg * K) % N
        for t in range(N):
            p = (base + t) % N
            best[:, :, si, t] = LOGU[p[..., 0]] + LOGA[p[..., :-1], p[..., 1:]].sum(-1)
    return best, K


def encrypt_plain(pt, pl, S0, g, law, f):
    St = S0; acc = 0; ct = []
    for i, p in enumerate(pt):
        if pl[i] == 0 and i > 0: St += acc; acc = 0
        ct.append(int((p - FTAB[f, law_index(St, int(pl[i]), law)]) % N))
        acc += int(WTS[g][p]) if g in WTS else 1
    return np.array(ct)


if __name__ == "__main__":
    t0 = time.time()
    print(f"{len(FN)} functions: {FN}")
    Ly = CK.layout(); c = Ly["c"]; sec = Ly["sec"]; jj = Ly["j"]
    segs = []
    for k, off in STARTS:
        ix = np.where(sec == k)[0][off:off + NR]
        assert jj[ix[0]] == 0, (k, off, jj[ix[0]])
        if len(ix) < NR:
            print(f"segment sec {k}+{off} has only {len(ix)} runes: left out"); continue
        segs.append((f"sec {k}+{off}", c[ix].astype(np.int64), jj[ix].astype(np.int64)))
    # controls: English with the word breaks of the first segment
    eng = np.array(english_corpus(9000)[3000:3000 + NR]); pl0 = segs[0][2]; fphi = FN.index("phi")
    ct = encrypt_plain(eng, pl0, 77, "prime", "S+j%5", fphi)
    sc, out = plain_state(ct, pl0, np.arange(AP), "prime", "S+j%5")
    j = np.unravel_index(int(sc.argmax()), sc.shape)
    print(f"control plaintext state (phi, prime, S+j%5, start 77): {sc.max():.1f} at f={FN[j[0]]} S0={j[1]} sign={SIGNS[j[2]]} t={j[3]}: {lp.to_latin(out[:, j[0], j[1], j[2], j[3]].tolist())[:90]}")
    flat = np.sort(sc.ravel()); print(f"   same control, scores of the wrong keys: median {np.median(flat):.1f}, second best {flat[-2]:.1f}")
    St = 1234; acc = 0; ct = []
    for i, p in enumerate(eng):
        if pl0[i] == 0 and i > 0: St += acc; acc = 0
        x = int((p + FTAB[fphi, St + int(pl0[i])]) % N); ct.append(x); acc += int(PR[x])
    sc, K = cipher_state(np.array(ct), pl0, np.arange(AC), "prime", "S+j")
    j = np.unravel_index(int(sc.argmax()), sc.shape)
    print(f"control cipher state (phi, prime, S+j, start 1234): {sc.max():.1f} at f={FN[j[0]]} S0={j[1]} sign={SIGNS[j[2]]} t={j[3]}"); sys.stdout.flush()
    best = []; comb = {}
    for mode in ("cipher", "plain"):
        for g in GS:
            for law in LAWS:
                tot_free = None; tot_same = None
                for name, sym, pl in segs:
                    if mode == "plain":
                        sc, out = plain_state(sym, pl, np.arange(AP), g, law)
                    else:
                        sc, K = cipher_state(sym, pl, np.arange(AC), g, law)
                    j = np.unravel_index(int(sc.argmax()), sc.shape)
                    if mode == "plain":
                        txt = lp.to_latin(out[:, j[0], j[1], j[2], j[3]].tolist())
                    else:
                        cs_, sg_ = SIGNS[j[2]]; txt = lp.to_latin(((cs_ * sym + sg_ * K[j[0], j[1]] + j[3]) % N).tolist())
                    best.append((float(sc.max()), f"{name}, {mode} state, g={g}, law={law}, f={FN[j[0]]}, S0={j[1]}, sign={SIGNS[j[2]]}, t={j[3]}", txt))
                    mx = sc.max(axis=1)
                    tot_free = mx if tot_free is None else tot_free + mx
                    tot_same = sc.copy() if tot_same is None else tot_same + sc
                j = np.unravel_index(int(tot_free.argmax()), tot_free.shape)
                comb[(mode, g, law, "S0 free")] = (float(tot_free.max()), float(np.median(tot_free)), float(tot_free.std()), f"f={FN[j[0]]} sign={SIGNS[j[1]]} t={j[2]}")
                j = np.unravel_index(int(tot_same.argmax()), tot_same.shape)
                comb[(mode, g, law, "S0 same")] = (float(tot_same.max()), float(np.median(tot_same)), float(tot_same.std()), f"f={FN[j[0]]} S0={j[1]} sign={SIGNS[j[2]]} t={j[3]}")
                print(f"  {mode} g={g} law={law}: best single so far {max(best)[0]:.1f}; summed over segments (S0 free) max {comb[(mode, g, law, 'S0 free')][0]:.1f} median {comb[(mode, g, law, 'S0 free')][1]:.1f}  [{time.time() - t0:.0f}s]"); sys.stdout.flush()
    best.sort(reverse=True)
    print("best single decodes:")
    for s, dsc, txt in best[:10]:
        print(f"  {s:.1f}  {dsc}\n       {txt}")
    sc_all = np.array([b[0] for b in best]); print(f"single bests per (segment, model): mean {sc_all.mean():.1f} sd {sc_all.std():.1f} max {sc_all.max():.1f}")
    print(f"summed over the {len(segs)} segments, best configurations:")
    for key, v in sorted(comb.items(), key=lambda kv: -(kv[1][0] - kv[1][1]) / max(kv[1][2], 1e-9))[:10]:
        print(f"  {key}: max {v[0]:.1f}, median {v[1]:.1f}, sd {v[2]:.1f} (z {(v[0] - v[1]) / v[2]:+.1f})  {v[3]}")
