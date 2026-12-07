"""Alphabets that follow each other by one fixed permutation g, with a fresh start alphabet per word:
    c_j = s_w( g^j (p_j) )        j = place in the word, s_w unknown and different for every word.
Then two runes of a cipher word are equal exactly when g^j(p_j) = g^k(p_k), so the full equality
pattern of every cipher word is the pattern of the "unrolled" plaintext word.  No key is needed:
for a given g the patterns of all cipher words are scored against a dictionary (60,000 most
frequent English words, frequency-weighted, letter spelling or rune spelling), and g itself is
searched by hill climbing (swap two images).  This covers progressive alphabets (g = a shift),
steps along rows of a grid (order five), multiplications, and any other fixed relation.
Controls: (1) Emerson enciphered with a random g and a fresh alphabet per word: is g recovered?
(2) noise with the same word lengths and the same shortage of doubles: how much does the climb
gain on text that has no g?
Usage: perm_step_climb.py [letters|runes] [restarts]"""
import sys, os, math, time
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
import cumsum_key as CK
from words2 import rune_spell, plain_spell, text_words
N = 29; LMIN, LMAX = 2, 14
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EPS = 1e-3


def canon(U):
    """hash of the equality pattern of every row of U (n x L)."""
    n, L = U.shape; h = np.zeros(n, dtype=np.int64); m = 1
    for j in range(L):
        f = np.full(n, j, dtype=np.int64)
        for k in range(j - 1, -1, -1):
            f = np.where(U[:, k] == U[:, j], k, f)
        h += f * m; m *= L
    return h


def nsym(U):
    n, L = U.shape; k = np.ones(n, dtype=np.int64)
    for j in range(1, L):
        new = np.ones(n, dtype=bool)
        for i in range(j): new &= U[:, i] != U[:, j]
        k += new
    return k


def chance(L, k):
    return np.exp(sum(np.log((N - i) / N) for i in range(0)) ) if False else np.array([math.prod((N - i) for i in range(int(kk))) / N ** L for kk in np.atleast_1d(k)])


class Dict:
    def __init__(self, spelling, maxn=60000):
        spell = plain_spell if spelling == "letters" else rune_spell
        by = {}
        with open(os.path.join(ROOT, "downloads", "wordfreq", "count_1w.txt"), encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i >= maxn: break
                w, n = line.split()
                try: x = list(spell(w.upper()))
                except Exception: continue
                if LMIN <= len(x) <= LMAX: by.setdefault(len(x), []).append((x, int(n)))
        self.V = {L: np.array([x for x, _ in v], dtype=np.int64) for L, v in by.items()}
        self.W = {L: np.array([n for _, n in v], dtype=float) for L, v in by.items()}
        for L in self.W: self.W[L] /= self.W[L].sum()


class Text:
    """cipher words grouped by length, with pattern hash and chance probability."""
    def __init__(self, words):
        self.h = {}; self.pc = {}; self.n = 0
        for L in range(LMIN, LMAX + 1):
            ws = [w for w in words if len(w) == L]
            if not ws: continue
            U = np.array(ws, dtype=np.int64); self.h[L] = canon(U); self.pc[L] = chance(L, nsym(U)); self.n += len(ws)


def score(g, D, T):
    P = [np.arange(N)]
    for j in range(1, LMAX): P.append(g[P[-1]])
    tot = 0.0
    for L, h in T.h.items():
        V = D.V[L]
        U = np.stack([P[j][V[:, j]] for j in range(L)], axis=1)
        hd = canon(U); u, inv = np.unique(hd, return_inverse=True); wt = np.bincount(inv, weights=D.W[L])
        ix = np.searchsorted(u, h); ix[ix >= len(u)] = 0
        pe = np.where(u[ix] == h, wt[ix], 0.0)
        tot += np.log((pe + EPS * T.pc[L]) / (1 + EPS)).sum() - np.log(T.pc[L]).sum()
    return tot


def climb(D, T, rng, start=None, label="", t0=None, verbose=True):
    g = rng.permutation(N) if start is None else start.copy(); best = score(g, D, T); sweep = 0
    while True:
        improved = False; sweep += 1
        pairs = [(a, b) for a in range(N) for b in range(a + 1, N)]; rng.shuffle(pairs)
        for a, b in pairs:
            g[a], g[b] = g[b], g[a]; s = score(g, D, T)
            if s > best + 1e-9: best = s; improved = True
            else: g[a], g[b] = g[b], g[a]
        # three-cycles of images as a second move
        for _ in range(150):
            a, b, c_ = rng.choice(N, 3, replace=False); old = g.copy()
            g[a], g[b], g[c_] = old[b], old[c_], old[a]; s = score(g, D, T)
            if s > best + 1e-9: best = s; improved = True
            else: g[:] = old
        if verbose: print(f"   {label} sweep {sweep}: gain over chance {best:+.1f} nats  [{time.time() - t0:.0f}s]"); sys.stdout.flush()
        if not improved or sweep >= 12: return g, best


def cycles(g):
    seen = set(); out = []
    for x in range(N):
        if x in seen: continue
        cyc = [x]; seen.add(x); y = g[x]
        while y != x: cyc.append(int(y)); seen.add(int(y)); y = g[y]
        out.append(cyc)
    return sorted(out, key=len, reverse=True)


def show(g): return " ".join("(" + " ".join(lp.LAT[x] for x in cy) + ")" for cy in cycles(g))


def cipher_words():
    Ly = CK.layout(); c = Ly["c"]; w = Ly["w"]
    starts = np.r_[0, np.flatnonzero(np.diff(w)) + 1]; lens = np.diff(np.r_[starts, len(c)])
    return [tuple(int(v) for v in c[s:s + l]) for s, l in zip(starts, lens)]


def encipher(pw, g, rng):
    P = [np.arange(N)]
    for j in range(1, 40): P.append(g[P[-1]])
    out = []
    for x in pw:
        s = rng.permutation(N); out.append(tuple(int(s[P[j][v]]) for j, v in enumerate(x)))
    return out


def nodouble_noise(lens, rng, leak=0.19):
    out = []; prev = -1
    for L in lens:
        wv = []
        for _ in range(L):
            v = int(rng.integers(N))
            while v == prev and rng.random() > leak: v = int(rng.integers(N))
            wv.append(v); prev = v
        out.append(tuple(wv))
    return out


if __name__ == "__main__":
    spelling = sys.argv[1] if len(sys.argv) > 1 else "letters"; R = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    t0 = time.time(); rng = np.random.default_rng(12)
    D = Dict(spelling); cw = cipher_words(); T = Text(cw)
    print(f"{spelling} spelling; dictionary words per length: " + ", ".join(f"{L}: {len(D.V[L])}" for L in sorted(D.V)) + f"; cipher words scored: {T.n}")
    ident = np.arange(N)
    print(f"real text, g = identity (one simple substitution per word): {score(ident, D, T):+.1f} nats over chance")
    # named candidates
    cand = {}
    for s in range(1, N): cand[f"shift by {s} in Gematria order"] = (ident + s) % N
    for wdt in (4, 5, 6, 7):
        cand[f"step along rows of {wdt}"] = np.array([min(wdt * (x // wdt) + (x % wdt + 1) % min(wdt, N - wdt * (x // wdt)), N - 1) if True else 0 for x in range(N)])
    for m in range(2, N):
        cand[f"multiply index+1 by {m}"] = (((ident + 1) * m) % N) - 1
    cand = {k: v for k, v in cand.items() if sorted(v.tolist()) == list(range(N))}
    res = sorted(((score(g, D, T), k) for k, g in cand.items()), reverse=True)
    print(f"{len(cand)} named permutations; best: " + "; ".join(f"{k} {s:+.1f}" for s, k in res[:5]) + f"; worst {res[-1][0]:+.1f}")
    # control 1: planted
    spell = plain_spell if spelling == "letters" else rune_spell
    pw = [list(spell(w)) for w in text_words(os.path.join(ROOT, "data", "texts", "emerson_essays1.txt"))[6000:6000 + 4000]]
    lens = [len(w) for w in cw]; pw = [x for x in pw if LMIN <= len(x) <= LMAX][:len(cw)]
    gt = rng.permutation(N); Tp = Text(encipher(pw, gt, rng))
    print(f"control 1 (Emerson, random g, fresh alphabet per word): score at the true g {score(gt, D, Tp):+.1f}, at the identity {score(ident, D, Tp):+.1f}")
    gf, sf = climb(D, Tp, rng, label="control 1", t0=t0)
    print(f"   climb from a random start: {sf:+.1f}; images of g recovered: {int((gf == gt).sum())} of {N}")
    # control 2: noise with the shortage of doubles
    Tn = Text(nodouble_noise(lens, rng))
    gn, sn = climb(D, Tn, rng, label="control 2 (noise without doubles)", t0=t0)
    print(f"control 2: best gain on noise {sn:+.1f}")
    # real text
    out = []
    for r in range(R):
        g, s = climb(D, T, rng, label=f"real text, start {r + 1}", t0=t0)
        out.append((s, g.copy())); print(f"real text, start {r + 1}: {s:+.1f}   g = {show(g)}"); sys.stdout.flush()
    out.sort(key=lambda t: -t[0])
    print(f"real text: best {out[0][0]:+.1f}; noise control {sn:+.1f}; planted control {sf:+.1f}")
    same = [int((out[0][1] == o[1]).sum()) for o in out[1:]]
    print("images shared between the best run and the others:", same)
