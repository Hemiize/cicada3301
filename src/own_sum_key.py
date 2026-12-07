"""Is the key of a word a function of the word's OWN printed numbers (index sum, prime sum, ...)?
The reader can compute these before deciphering; the encipherer needs a fixed point (encipher, check that the
result carries the number that selects the key used), which is easy to arrange by trial.
If key = F(number), two words with the same number share the key, so their runes at the same place are equal
as often as plaintext letters are, whatever the alphabets.
Two nulls: (1) the runes of every word in random order (keeps every symmetric number of the word, breaks the
places), (2) random flat texts with the doubles rule and the same word lengths.
Control: Emerson enciphered with a table of alphabets chosen by the index sum mod 29 of the cipher word
(fixed point found by trial; words without one get a random key).
Output: own_sum_key.txt"""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK, agx_lib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Ly = CK.layout(); c0 = Ly["c"].astype(int); n = len(c0); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L)
PR = np.array(lp.PRIME); N = 29; NP = 8
pos = np.arange(n) - first[wi]


def feats(c):
    ws = np.add.reduceat(c, first); ps = np.add.reduceat(PR[c], first)
    F = {}
    F["index sum"] = ws; F["prime sum"] = ps
    for m in list(range(3, 41)) + [58, 59, 61, 87, 101]:
        F[f"index sum mod {m}"] = ws % m; F[f"prime sum mod {m}"] = ps % m
    F["sum of (index+1)"] = ws + L
    F["sum of (index+1) mod 29"] = (ws + L) % N
    F["sum of squares mod 29"] = np.add.reduceat(c * c, first) % N
    pr = np.ones(nw, dtype=np.int64)
    for j in range(int(L.max())):
        ok = L > j; pr[ok] = pr[ok] * (c[first[ok] + j] + 1) % N
    F["product of (index+1) mod 29"] = pr
    xr = np.zeros(nw, dtype=np.int64)
    for j in range(int(L.max())):
        ok = L > j; xr[ok] ^= c[first[ok] + j]
    F["XOR of the indices"] = xr
    F["odd-index runes in the word"] = np.add.reduceat(c % 2, first)
    F["largest index"] = np.maximum.reduceat(c, first); F["smallest index"] = np.minimum.reduceat(c, first)
    F["alternating sum mod 29"] = np.add.reduceat(c * np.where(pos % 2 == 0, 1, -1), first) % N
    F["place-weighted sum mod 29"] = np.add.reduceat(c * (pos + 1), first) % N
    F["place-weighted prime sum mod 29"] = np.add.reduceat(PR[c] * (pos + 1), first) % N
    F["index sum mod 29, length"] = (ws % N) * 50 + L; F["prime sum mod 29, length"] = (ps % N) * 50 + L
    F["index sum mod 5, length"] = (ws % 5) * 50 + L; F["prime sum mod 5, length"] = (ps % 5) * 50 + L
    F["index sum, length"] = ws * 50 + L; F["prime sum, length"] = ps * 50 + L
    F["index sum mod length"] = np.where(L > 1, ws % np.maximum(L, 1), -1); F["prime sum mod length"] = np.where(L > 1, ps % np.maximum(L, 1), -1)
    F["prime sum mod 29, index sum mod 29"] = (ps % N) * N + ws % N
    isp = np.array([int(lp_is_prime(int(x))) for x in ps]); F["prime sum is prime, length"] = isp * 50 + L
    for nm in list(F):
        F[nm] = np.where(L >= 3, F[nm], -1)          # short words: the number fixes the runes
    return F, ws % 2


def lp_is_prime(x):
    if x < 2: return False
    i = 2
    while i * i <= x:
        if x % i == 0: return False
        i += 1
    return True


def grid(c):
    G = np.full((nw, NP), -1)
    for j in range(NP):
        ok = L > j; G[ok, j] = c[first[ok] + j]
    return G


def eqpairs(G, lab):
    ok = lab >= 0; u, inv = np.unique(lab[ok], return_inverse=True); Gs = G[ok]
    eq = 0; tot = 0
    for j in range(NP):
        h = Gs[:, j] >= 0
        M = np.zeros((len(u), N)); np.add.at(M, (inv[h], Gs[h, j]), 1)
        eq += (M * (M - 1) / 2).sum(); r = M.sum(1); tot += (r * (r - 1) / 2).sum()
    return eq, tot


def stats(c):
    F, beta = feats(c); G = grid(c); o = {}
    for kind, kn in ((0, "even-sum"), (1, "odd-sum"), (2, "all")):
        sel = np.ones(nw, bool) if kind == 2 else beta == kind
        for nm, lab in F.items():
            e, t = eqpairs(G[sel], lab[sel]); o[(kn, nm)] = (e, t)
    return o


def inword_shuffle(c, rng):
    key = wi + rng.random(n); return c[np.argsort(key, kind="stable")]


def flat_text(rng):
    x = rng.integers(0, N, n)
    for i in range(1, n):
        if x[i] == x[i - 1] and rng.random() < 0.81:
            x[i] = (x[i] + rng.integers(1, N)) % N
    return x


def report(P, c, tag, rng, nnull=120):
    ob = stats(c); keys = list(ob)
    A = []
    for _ in range(nnull):
        st = stats(inword_shuffle(c, rng)); A.append([st[k][0] for k in keys])
    A = np.array(A); B = []
    for _ in range(nnull // 2):
        st = stats(flat_text(rng)); B.append([st[k] for k in keys])
    B = np.array(B)                                             # (e, t)
    rB = B[:, :, 0] / np.maximum(B[:, :, 1], 1)
    rows = []
    for i, k in enumerate(keys):
        e, t = ob[k]
        if t < 500: continue
        z1 = (e - A[:, i].mean()) / (A[:, i].std() + 1e-9)
        z2 = (e / t - rB[:, i].mean()) / (rB[:, i].std() + 1e-9)
        rows.append((z1, z2, k, int(e), A[:, i].mean(), int(t)))
    z1 = np.array([r[0] for r in rows]); z2 = np.array([r[1] for r in rows])
    P(f"\n== {tag}: {len(rows)} tests; against runes shuffled inside the words: z mean {z1.mean():+.2f}, sd {z1.std():.2f}, largest {z1.max():+.1f}; "
      f"against flat random texts: mean {z2.mean():+.2f}, sd {z2.std():.2f}, largest {z2.max():+.1f}")
    for r in sorted(rows, key=lambda r: -r[0])[:8]:
        P(f"   z {r[0]:+5.1f} / {r[1]:+5.1f}  {r[2][0]:9s} {r[2][1]}: {r[3]} equal of {r[5]} (shuffled {r[4]:.0f})")
    return rows


def plant(rng, tok, mod=29):
    T = np.array([[rng.permutation(N) for _ in range(5)] for _ in range(mod)])
    c = np.zeros(n, int); t0 = int(rng.integers(0, len(tok) - 3 * nw)); k = t0; hit = 0
    bylen = {}
    for x in tok:
        bylen.setdefault(len(x), []).append(x)
    for i in range(nw):
        l = int(L[i]); p = bylen[l][int(rng.integers(len(bylen[l])))] if l in bylen else rng.integers(0, N, l)
        done = False
        for v in rng.permutation(mod):
            y = T[v][np.arange(l) % 5, p]
            if y.sum() % mod == v:
                done = True; break
        if not done:
            y = rng.integers(0, N, l)
        hit += done; c[first[i]:first[i] + l] = y
    return c, hit


if __name__ == "__main__":
    out = open(os.path.join(ROOT, "own_sum_key.txt"), "w", encoding="utf-8")

    def P(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); out.write(s + "\n"); out.flush()

    rng = np.random.default_rng(3)
    report(P, c0, "the text", rng)
    tok = agx_lib.english_tokens()
    for t in range(2):
        cp, hit = plant(rng, tok)
        report(P, cp, f"control {t + 1}: alphabets chosen by the cipher word's index sum mod 29 ({hit} of {nw} words found a fixed point)", rng, nnull=40)
