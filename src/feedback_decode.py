"""Feedback ciphers with unlimited memory, tested by direct decryption.
Key for rune i = f(S) mod 29, where S is a running total that grows without reduction:
   plaintext state:  S_i = S_(i-1) + w(p_i)     (sequential decryption, no key needed)
   ciphertext state: S_i = S_(i-1) + w(c_i)     (the key stream follows from the cipher text)
w = rune index, index + 1, Gematria prime, prime - 1;  f = identity, phi, sigma, tau, rad,
largest / smallest prime factor, Omega, sum of prime factors, pi(x), x-th prime, next and
previous prime, digit sum, digit reversal, x^2, triangular, 2x+1 ...;  start value S_0 =
0..300 (plaintext state) or 0..3000 (ciphertext state).
plaintext = +-sym +- key + t, all 29 shifts, sym = cipher rune or cipher difference.
Because f of a growing integer is pseudo-random, such a cipher is flat and would pass every
statistical test of the earlier rounds.  Score: bigram log-likelihood of the first 60 runes
of every unsolved section (English about -151, noise about -195)."""
import sys, os, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
_argv = sys.argv; sys.argv = ["x"]
import expr_sweep as e
import interrupt_dp as q
sys.argv = _argv
sys.stdout.reconfigure(encoding="utf-8")
import lp
from solved import S
from fingerprint import english_corpus
N = 29; NR = 60
PR = np.array(lp.PRIME, dtype=np.int64)
LOGA = q._LOGA.astype(np.float32); LOGU = q._LOGU.astype(np.float32)
WTS = {"index": np.arange(N), "index+1": np.arange(N) + 1, "prime": PR, "prime-1": PR - 1}
XMAX = 3000 + (NR + 2) * 110 + 10
xs = np.arange(XMAX, dtype=np.int64)
FT = {"x": xs % N}
for fn in e.U:
    try:
        v, ok = e.apply(fn, np.maximum(xs, 2))
        FT[fn] = (np.asarray(v) % N).astype(np.int64)
    except Exception as ex:
        print("skip", fn, ex)
FN = sorted(FT)
FTAB = np.stack([FT[f] for f in FN])                    # (F, XMAX)
SIGNS = [(1, 1), (1, -1), (-1, 1), (-1, -1)]


def plain_state(sym, S0s, w):
    """Sequential decryption for all (f, S0, sign, t).  Returns score array (F, S0, 4, 29) and the plaintexts."""
    F = len(FN); A = len(S0s)
    St = np.broadcast_to(np.asarray(S0s)[None, :, None, None], (F, A, 4, N)).copy()
    cs = np.array([s[0] for s in SIGNS])[None, None, :, None]; sg = np.array([s[1] for s in SIGNS])[None, None, :, None]
    t = np.arange(N)[None, None, None, :]
    fi = np.arange(F)[:, None, None, None]
    score = np.zeros((F, A, 4, N), np.float32); prev = None
    out = np.zeros((len(sym), F, A, 4, N), np.int8)
    for i, c in enumerate(sym):
        k = FTAB[fi, St]
        p = (cs * int(c) + sg * k + t) % N
        score += LOGU[p] if prev is None else LOGA[prev, p]
        prev = p; out[i] = p
        St = St + w[p]
    return score, out


def cipher_state(sym, c_for_state, S0s, w):
    """Key from the running total of the cipher runes.  Returns scores (F, S0, 4, 29)."""
    tot = np.concatenate([[0], np.cumsum(w[c_for_state])])[:len(sym)]        # total of the runes before i
    X = np.asarray(S0s)[:, None] + tot[None, :]                                # (A, n)
    K = FTAB[:, X]                                                             # (F, A, n)
    best = np.zeros((len(FN), len(S0s), 4, N), np.float32)
    for si, (cs, sg) in enumerate(SIGNS):
        base = (cs * sym[None, None, :] + sg * K) % N                          # (F, A, n)
        for t in range(N):
            p = (base + t) % N
            best[:, :, si, t] = LOGU[p[..., 0]] + LOGA[p[..., :-1], p[..., 1:]].sum(-1)
    return best, K


if __name__ == "__main__":
    t0 = time.time()
    print(f"{len(FN)} functions: {FN}")
    rng = np.random.default_rng(3)
    eng = np.array(english_corpus(9000)[3000:3000 + NR])
    # controls
    w = WTS["prime"]; fidx = FN.index("phi"); St = 77; ct = []
    for p in eng:
        ct.append(int((p - FTAB[fidx, St]) % N)); St += int(w[p])
    sc, out = plain_state(np.array(ct), np.arange(0, 301), w)
    j = np.unravel_index(int(sc.argmax()), sc.shape)
    print(f"control plaintext state (phi of running prime total, start 77): {sc.max():.1f} at f={FN[j[0]]} S0={j[1]} sign={SIGNS[j[2]]} t={j[3]}: {lp.to_latin(out[:, j[0], j[1], j[2], j[3]].tolist())}")
    St = 1234; ct = []
    for p in eng:
        x = int((p + FTAB[fidx, St]) % N); ct.append(x); St += int(w[x])
    sc, K = cipher_state(np.array(ct), np.array(ct), np.arange(0, 3001), w)
    j = np.unravel_index(int(sc.argmax()), sc.shape)
    print(f"control ciphertext state (start 1234): {sc.max():.1f} at f={FN[j[0]]} S0={j[1]} sign={SIGNS[j[2]]} t={j[3]}"); sys.stdout.flush()
    best = []
    for k in (7, 8, 9, 11, 12, 13, 14, 15):
        c = np.array(lp.idx(S[k])[:NR + 1], dtype=np.int64)
        d = (c[1:] - c[:-1]) % N
        for wn, w in WTS.items():
            for dom, sym in (("runes", c[:NR]), ("differences", d)):
                sc, out = plain_state(sym, np.arange(0, 301), w)
                j = np.unravel_index(int(sc.argmax()), sc.shape)
                best.append((float(sc.max()), f"sec {k} plaintext state, {dom}, w={wn}, f={FN[j[0]]}, S0={j[1]}, sign={SIGNS[j[2]]}, t={j[3]}", lp.to_latin(out[:, j[0], j[1], j[2], j[3]].tolist())))
                sc, K = cipher_state(sym, c[:NR] if dom == "runes" else c[1:], np.arange(0, 3001), w)
                j = np.unravel_index(int(sc.argmax()), sc.shape)
                kk = K[j[0], j[1]]; cs_, sg_ = SIGNS[j[2]]
                best.append((float(sc.max()), f"sec {k} ciphertext state, {dom}, w={wn}, f={FN[j[0]]}, S0={j[1]}, sign={SIGNS[j[2]]}, t={j[3]}", lp.to_latin(((cs_ * sym + sg_ * kk + j[3]) % N).tolist())))
        print(f"  sec {k} done, best so far {max(best)[0]:.1f}  [{time.time() - t0:.0f}s]"); sys.stdout.flush()
    best.sort(reverse=True)
    print("best decodes:")
    for s, dsc, txt in best[:8]:
        print(f"  {s:.1f}  {dsc}\n       {txt}")
