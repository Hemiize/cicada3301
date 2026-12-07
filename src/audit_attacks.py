"""Independent audit, part 4: two cheap attacks, each with a planted control first.
Attack 1 (split stream): only the runes of odd-sum words carry a key stream (key index counts odd-word
  runes only), with the 'skip instead of a double' rule against the previous rune of the full text.
  Keys: primes, primes-1, Fibonacci, naturals, squares, triangular; offsets 0-299; p = c-k, k-c, c+k;
  first 80 odd-word runes after each section start.  Score: English rune trigram model.
Attack 2 (even-word block key, any tableau): even-sum words only; key value for place j of the t-th
  even-sum word = K[o + W t + (j mod 5)] (W = 1..7) or K[o + cum5(t) + (j mod 5)]; t counted over the
  whole text or restarted per section; c = T[key][p] with any tableau T, so the (key, cipher) table is
  far from independent.  Chi-square z of that table.
Output: audit_attacks.txt"""
import sys, math
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, "C:/Claude/cicada3301/src")
import cumsum_key as CK, agx_lib

N = 29
rng = np.random.default_rng(1033)
out = []
def pr(*a):
    s = " ".join(str(x) for x in a); print(s); out.append(s)

Ly = CK.layout(); C0 = Ly["c"].astype(int); n = len(C0); sec = Ly["sec"]
wi = Ly["w"] - Ly["w"][0]; L = np.bincount(wi); nw = len(L); first = np.r_[0, np.cumsum(L)[:-1]]; pos = np.arange(n) - first[wi]
beta = np.add.reduceat(C0, first) % 2

# key sequences
lim = 700000
sv = np.ones(lim, bool); sv[:2] = False
for i in range(2, int(lim ** .5) + 1):
    if sv[i]: sv[i*i::i] = False
primes = np.flatnonzero(sv)[:40000]
M = 40000
fib = np.zeros(M, np.int64); fib[1] = 1
for i in range(2, M): fib[i] = (fib[i-1] + fib[i-2]) % N
nat = np.arange(M)
KEYS = {"primes": primes % N, "primes-1": (primes - 1) % N, "fibonacci": fib % N, "naturals": nat % N,
        "squares": (nat * nat) % N, "triangular": (nat * (nat + 1) // 2) % N}

# English trigram LM over the joined rune stream
e = np.concatenate(agx_lib.english_tokens())
T3 = np.bincount((e[:-2] * N + e[1:-1]) * N + e[2:], minlength=N**3).reshape(N, N, N) + 0.1
LM = np.log(T3 / T3.sum(2, keepdims=True))
def eng_score(p): return LM[p[:-2], p[1:-1], p[2:]].sum()
# reference: English 80-rune windows and random
ew = np.array([eng_score(e[s:s+80]) for s in rng.integers(0, len(e) - 80, 300)])
rw = np.array([eng_score(rng.integers(0, N, 80)) for _ in range(300)])
pr(f"LM reference, 80 runes: English {ew.mean():.1f} +- {ew.std():.1f}; random {rw.mean():.1f} +- {rw.std():.1f}")

OPS = {"p=c-k": (lambda cc, k: (cc - k) % N, lambda p, k: (p + k) % N),
       "p=k-c": (lambda cc, k: (k - cc) % N, lambda p, k: (k - p) % N),
       "p=c+k": (lambda cc, k: (cc + k) % N, lambda p, k: (p - k) % N)}

def decode(cs, prevs, K, o, op, beam=6):
    dec, enc = OPS[op]
    states = [(0.0, o, (), )]
    for t in range(len(cs)):
        new = []
        for sc, j, hist in states:
            if j + 2 >= len(K): continue
            for skip in (0, 1):
                jj = j + skip
                p = dec(cs[t], K[jj])
                if skip and enc(p, K[j]) != prevs[t]: continue
                h = hist + (p,)
                s2 = sc + (LM[h[-3], h[-2], h[-1]] if len(h) >= 3 else 0.0)
                new.append((s2, jj + 1, h[-2:] if len(h) >= 2 else h))
        new.sort(key=lambda x: -x[0]); states = new[:beam]
    return states[0][0] if states else -1e9

def attack1(c, starts, label, offsets=range(300), keys=KEYS):
    oddslot = beta[wi] == 1
    res = []
    for s0 in starts:
        S = np.flatnonzero(oddslot & (np.arange(n) >= s0))[:80]
        cs = c[S]; prevs = c[S - 1]
        for kn, K in keys.items():
            for op in OPS:
                for o in offsets:
                    res.append((decode(cs, prevs, K, o, op), s0, kn, op, o))
    res.sort(key=lambda x: -x[0])
    pr(f"{label}: {len(res)} decodes; best five: " + "; ".join(f"{r[0]:.1f} start {r[1]} {r[2]} {r[3]} o={r[4]}" for r in res[:5]))
    sc = np.array([r[0] for r in res]); pr(f"   score distribution: median {np.median(sc):.1f}, 99.9% {np.quantile(sc, .999):.1f}, max {sc.max():.1f}")
    return res

sec_starts = [int(np.flatnonzero(sec == s)[0]) for s in range(7, 16)]

# ---- Attack 1 control: plant English into odd-word slots of section 8, key primes-1 from 137, p=c-k, skip rule
pc = C0.copy(); oddslot = beta[wi] == 1
S = np.flatnonzero(oddslot & (np.arange(n) >= sec_starts[1]))[:400]
pt = e[5000:5000 + len(S)]; K = KEYS["primes-1"]; j = 137; skips = 0
for t, i in enumerate(S):
    x = (pt[t] + K[j]) % N
    if x == pc[i-1]: j += 1; x = (pt[t] + K[j]) % N; skips += 1
    pc[i] = x; j += 1
pr(f"Attack 1 control: English planted in the odd-word runes of section 8 (primes-1 from element 137, {skips} skips in 400 runes)")
attack1(pc, [sec_starts[1]], "   control, section 8 only, all keys/offsets", offsets=range(300))
pr("Attack 1 on the real text, nine section starts:")
attack1(C0, sec_starts, "   real")

# ---- Attack 2
ev = np.flatnonzero(beta == 0)
evrun = np.concatenate([np.arange(first[q], first[q] + L[q]) for q in ev])
ev_t = np.repeat(np.arange(len(ev)), L[ev]); ev_j = pos[evrun]; ev_sec = sec[evrun]
# per-section restart counter
ev_ts = ev_t.copy()
for s in range(7, 16):
    m = ev_sec == s
    if m.any(): ev_ts[m] = ev_t[m] - ev_t[m].min()
cum5 = np.r_[0, np.cumsum(np.minimum(L[ev], 5))[:-1]]
def idx_variants(tt):
    out_ = {}
    for W in range(1, 8): out_[f"W={W}"] = W * tt + (ev_j % 5)
    return out_
IDX = {}
for nm, v in idx_variants(ev_t).items(): IDX["global " + nm] = v
for nm, v in idx_variants(ev_ts).items(): IDX["per-section " + nm] = v
IDX["global cum5"] = cum5[ev_t] + (ev_j % 5)
df = (N - 1) ** 2
def chiz(kv, cv):
    T = np.bincount(kv * N + cv, minlength=N * N).reshape(N, N).astype(float)
    E = T.sum(1, keepdims=True) * T.sum(0, keepdims=True) / T.sum()
    return ((T - E) ** 2 / np.maximum(E, 1e-9)).sum(), T.sum()
def attack2(cv, label, offsets=range(300)):
    best = []
    for kn, K in KEYS.items():
        for iname, I in IDX.items():
            for o in offsets:
                ii = I + o
                if ii.max() >= len(K): continue
                ch, tot = chiz(K[ii], cv); best.append(((ch - df) / math.sqrt(2 * df), kn, iname, o))
    best.sort(key=lambda x: -x[0]); zs = np.array([b[0] for b in best])
    pr(f"{label}: {len(best)} tests, best z {best[0][0]:.2f} ({best[0][1]}, {best[0][2]}, o={best[0][3]}), next {best[1][0]:.2f}, {best[2][0]:.2f}; mean z {zs.mean():+.2f}")
    return best
# control: plant English into even-word runes with c = T[key][p], random tableau, primes-1, global W=5, o=37
Tab = np.array([rng.permutation(N) for _ in range(N)])
kk = KEYS["primes-1"][IDX["global W=5"] + 37]
ptx = e[20000:20000 + len(evrun)]
cv_plant = Tab[kk, ptx]
pr("Attack 2 control (all even-sum words planted, tableau random, primes-1, global W=5, o=37):")
attack2(cv_plant, "   control")
half = np.isin(ev_t, rng.choice(len(ev), len(ev) // 2, replace=False))
cv_half = np.where(half, cv_plant, C0[evrun])
attack2(cv_half, "   control with only half of the even-sum words planted")
pr("Attack 2 on the real even-sum words:")
attack2(C0[evrun], "   real")
# null: random key sequences of the same length (max z over the same number of tests is the look-elsewhere reference)
zmax = []
for _ in range(3):
    Kr = {k: rng.integers(0, N, M) for k in KEYS}
    bb = []
    for kn, K in Kr.items():
        for iname, I in IDX.items():
            for o in range(0, 300, 3):
                ii = I + o
                ch, _ = chiz(K[ii], C0[evrun]); bb.append((ch - df) / math.sqrt(2 * df))
    zmax.append(max(bb))
pr(f"   null (random key sequences, one third of the offsets): best z {np.round(zmax, 2)}")
open("C:/Claude/cicada3301/audit_attacks.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
