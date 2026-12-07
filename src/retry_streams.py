"""Open task in the open-liber-primus ledger ('streams under the collision-retry rule'): the key
streams of the read pages, but whenever the cipher rune would repeat the one before, the key
element is skipped and the next one used.  A plain decode loses phase at the first skip.
Decoder: at every rune two readings - no skip, or a skip (only possible where the plaintext read
with the next key element would have made a double with the skipped one) - kept in a small beam;
score = English bigram log-likelihood of the first 80 runes.
Keys: primes, primes - 1, Fibonacci, naturals, squares, triangular numbers; start 0..299; p = c - k,
c + k, k - c; plaintext also through Atbash: 6 x 300 x 3 x 2 = 10,800 keys per start; 13 starts
(8 sections, 5 titled starts).  Control: English enciphered with primes - 1 from element 137
under the rule (80 % of the would-be doubles skipped)."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, agx_lib
from solved import S
N = 29; M = 80
toks = agx_lib.english_tokens(); stream = np.concatenate(toks[:60000])
A = np.full((N, N), 0.5); np.add.at(A, (stream[:-1], stream[1:]), 1); LOG = np.log(A / A.sum(1, keepdims=True)); U = np.log((np.bincount(stream, minlength=N) + 0.5) / (len(stream) + 14.5))
PR = lp.primes(4000)


def fib(n):
    a, b, o = 1, 1, []
    for _ in range(n): o.append(a % N); a, b = b, a + b
    return o


LEN = 300 + 2 * M + 10
STREAMS = {"primes": [p % N for p in PR[:LEN]], "primes - 1": [(p - 1) % N for p in PR[:LEN]], "fibonacci": fib(LEN), "naturals": [k % N for k in range(LEN)],
           "squares": [k * k % N for k in range(LEN)], "triangular": [k * (k + 1) // 2 % N for k in range(LEN)]}
MODES = {"p = c - k": (lambda c, k: (c - k) % N, lambda p, k: (p + k) % N), "p = c + k": (lambda c, k: (c + k) % N, lambda p, k: (p - k) % N),
         "p = k - c": (lambda c, k: (k - c) % N, lambda p, k: (k - p) % N)}


def decode(c, ks, dec, enc, atb):
    """best score and plaintext over all skip patterns allowed by the rule."""
    beam = {0: (0.0, [])}                         # key pointer -> (score, plaintext)
    for i, ci in enumerate(c):
        new = {}
        for n, (sc, pl) in beam.items():
            opts = [(n + 1, dec(ci, ks[n]))]
            if i > 0:
                p2 = dec(ci, ks[n + 1])
                if enc(p2, ks[n]) == c[i - 1]: opts.append((n + 2, p2))
            for n2, p in opts:
                q = 28 - p if atb else p
                s2 = sc + (LOG[pl[-1], q] if pl else U[q])
                if n2 not in new or s2 > new[n2][0]: new[n2] = (s2, pl + [q])
        beam = dict(sorted(new.items(), key=lambda kv: -kv[1][0])[:6])
    return max(beam.values(), key=lambda v: v[0])


def sweep(c, label):
    res = []
    for sn, ks in STREAMS.items():
        for off in range(300):
            kk = ks[off:]
            for mn, (dec, enc) in MODES.items():
                for atb in (0, 1):
                    sc, pl = decode(c, kk, dec, enc, atb); res.append((sc, sn, off, mn, atb, pl))
    res.sort(key=lambda r: -r[0]); sc = np.array([r[0] for r in res])
    b = res[0]; print(f"{label}: best {b[0]:.1f} ({b[1]} from {b[2]}, {b[3]}{', atbash' if b[4] else ''}): {lp.to_latin(b[5])[:70]};  all keys {sc.mean():.1f} +- {sc.std():.1f}, second {sc[1]:.1f}", flush=True)
    return b[0]


# control
rng = np.random.default_rng(1); ks = STREAMS["primes - 1"][137:]
for s0 in range(5000, 9000, 80):
    pt = stream[s0:s0 + M]; ct = []; n = 0; skips = 0
    for p in pt:
        cc = (p + ks[n]) % N
        if ct and cc == ct[-1] and rng.random() < 0.8: n += 1; skips += 1; cc = (p + ks[n]) % N
        ct.append(cc); n += 1
    if skips >= 3 and min(i for i in range(1, M) if (pt[i] + ks[i]) % N == ct[i - 1]) < 30: break
eng = [sum(LOG[a, b] for a, b in zip(stream[s:s + M - 1], stream[s + 1:s + M])) + U[stream[s]] for s in range(0, 200000, 997)]
print(f"English windows of {M} runes: {np.mean(eng):.1f} +- {np.std(eng):.1f}; control has {skips} skipped key elements")
sweep(np.array(ct), "control")
starts = [(f"section {k}", 0) for k in (7, 8, 9, 11, 12, 13, 14, 15)] + [(f"section {k}", a0) for k, a0 in ((8, 119), (8, 812), (13, 1433), (14, 1468), (15, 3008))]
for nm, a0 in starts:
    k = int(nm.split()[1]); c = np.array(lp.idx(S[k])[a0:a0 + M]); sweep(c, f"{nm} from rune {a0}")
