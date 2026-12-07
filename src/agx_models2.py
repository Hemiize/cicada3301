"""agx: second set of mechanisms, aimed at what set 1 (agx_models.txt) left open:
  - the deficit next door (fact 5): keys whose place index WALKS and never stays (disk / rotor
    nudged every word), or two interleaved key sets;
  - the equal-length gap in both classes (fact 6): a dodge rule against the latest earlier word of
    the same length, either of any class ('len', as in set 1) or of the same class ('class');
    and a per-length additive progression for the odd class.
Frame as in agx_models.py (A five place alphabets, odd result -> B random redrawn until odd,
doubles rule 0.81).  usage: agx_models2.py [nsim]"""
import sys, os
sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, agx_lib as A, agx_models as G


class Walk:
    """every place j has its own disk index i_j; after each A word it moves by a step drawn from
    `steps` (no zero step, so the next word never reuses the alphabet); with probability r per word
    the place jumps to a fresh region; alphabet = K_j[i_j], K_j independent random alphabets"""
    def __init__(s, rng, r=0.3, steps=(-2, -1, 1, 2), per="A"):
        s.r = rng; s.rr = r; s.steps = np.array(steps); s.i = [0] * 5; s.K = [dict() for _ in range(5)]; s.base = 0
        s.per = per; s.last = 0
    def mv(s):
        for j in range(5):
            if s.r.random() < s.rr: s.base += 1000; s.i[j] = s.base
            else: s.i[j] += int(s.r.choice(s.steps))
    def get(s, L, nt, na):
        n = 1 if s.per == "A" else nt - s.last
        s.last = nt
        for _ in range(n): s.mv()
        out = []
        for j in range(5):
            if s.i[j] not in s.K[j]: s.K[j][s.i[j]] = G.new_alph(s.r)
            out.append(s.K[j][s.i[j]])
        return out


class WalkLen(Walk):
    """as Walk, but the step is set by the word length: +1 for odd lengths, -1 for even lengths
    (taken before the word, so two words of equal length k apart never meet when k is odd... )"""
    def get(s, L, nt, na):
        for j in range(5):
            if s.r.random() < s.rr: s.base += 1000; s.i[j] = s.base
            else: s.i[j] += (1 if L % 2 else -1)
        out = []
        for j in range(5):
            if s.i[j] not in s.K[j]: s.K[j][s.i[j]] = G.new_alph(s.r)
            out.append(s.K[j][s.i[j]])
        return out


class Alt2:
    """two interleaved sticky key sets, used by turns (A word number mod 2)"""
    def __init__(s, rng, q=0.5): s.S = [G.Sticky(rng, q), G.Sticky(rng, q)]
    def get(s, L, nt, na): return s.S[na % 2].get(L, nt, na)

class Ring:
    """per place a small rotor of R alphabets; after every A word (or text word) the pointer moves by
    a random non-zero step mod R, so the next word never reuses the alphabet; every slot is replaced
    by a fresh alphabet with probability r per word"""
    def __init__(s, rng, R=3, r=0.3, per="A"):
        s.r = rng; s.R = R; s.rr = r; s.per = per; s.last = 0
        s.K = [[G.new_alph(rng) for _ in range(R)] for _ in range(5)]; s.i = [0] * 5
    def mv(s):
        for j in range(5):
            s.i[j] = (s.i[j] + int(s.r.integers(1, s.R))) % s.R
            for t in range(s.R):
                if s.r.random() < s.rr: s.K[j][t] = G.new_alph(s.r)
    def get(s, L, nt, na):
        n = 1 if s.per == "A" else nt - s.last
        s.last = nt
        for _ in range(n): s.mv()
        return [s.K[j][s.i[j]] for j in range(5)]


def generate2(rng, keycls, kw, pmode="shuf", dodge=0.0, mode="len", win=12, oddprog=0):
    """mode 'len': dodge against the latest earlier word of the same length (any class);
    'class': against the latest earlier word of the same length and the same parity class.
    oddprog: if > 0, B words are not random but English under a per-length additive key that
    advances by oddprog at every B word of that length (k_{L,n+1} = k_{L,n} + oddprog, per place)"""
    ks = keycls(rng, **kw); out = []; prev = -1; na = 0
    last = {}; oddkey = {}; oddfirst = []
    for nt, p in enumerate(G.plain(rng, pmode)):
        L = len(p); Ak = ks.get(L, nt, na); na += 1
        y = np.array([Ak[j % 5][p[j]] for j in range(L)])
        def finish(y, cls):
            if mode in ("first", "firstany"):
                if cls == 1 and dodge > 0:
                    bad = {r for (t, l, r) in oddfirst if nt - t <= 5 and (mode == "firstany" or l == L)}
                    if y[0] in bad and rng.random() < dodge:
                        y = y.copy(); y[0] = rng.choice([v for v in range(29) if v not in bad])
                return A.dbl_rule(y, prev, rng)
            key = (cls, L) if mode == "class" else L
            if dodge > 0 and key in last and nt - last[key][0] <= win:
                ref = last[key][1]
                for j in range(L):
                    if y[j] == ref[j] and rng.random() < dodge: y[j] = (y[j] + rng.integers(1, 29)) % 29
            return A.dbl_rule(y, prev, rng)
        y = finish(y, 0)
        if y.sum() % 2:
            if oddprog:
                k = oddkey.get(L)
                if k is None: k = rng.integers(0, 29, L)
                tries = 0
                while True:
                    y = finish((p + k) % 29, 1); tries += 1
                    if y.sum() % 2: break
                    k = (k + oddprog) % 29
                    if tries > 60: y = finish(rng.integers(0, 29, L), 1)
                    if y.sum() % 2: break
                oddkey[L] = (k + oddprog) % 29
            else:
                while True:
                    y = finish(rng.integers(0, 29, L), 1)
                    if y.sum() % 2: break
        cls = int(y.sum() % 2)
        if cls == 1: oddfirst.append((nt, L, int(y[0]))); oddfirst = oddfirst[-12:]
        out.append(y); prev = y[-1]
        last[(cls, L) if mode == "class" else L] = (nt, y)
    return out


MODELS = {
    "ring R=3 r=.1 + dodge.5 len":        (Ring, {"R": 3, "r": 0.1}, 0.5, "len", 0),
    "ring R=3 r=.1 + dodge.4 class":      (Ring, {"R": 3, "r": 0.1}, 0.4, "class", 0),
    "ring R=3 r=.15 + odd first-rune dodge 1.0": (Ring, {"R": 3, "r": 0.15}, 1.0, "first", 0),
    "ring R=3 r=.15 + odd first-rune dodge .9":  (Ring, {"R": 3, "r": 0.15}, 0.9, "first", 0),
    "ring R=3 r=.15 + odd first dodge, any length": (Ring, {"R": 3, "r": 0.15}, 1.0, "firstany", 0),
    "sticky/A q=.6 + odd first-rune dodge 1.0":  (G.Sticky, {"q": 0.6}, 1.0, "first", 0),
    "lencons/A q=.95 + odd first-rune dodge 1.0": (G.LenCons, {"q": 0.95}, 1.0, "first", 0),
    "sticky/A q=.62 + dodge.5 len":       (G.Sticky, {"q": 0.62}, 0.5, "len", 0),
    "ring R=3 r=.15":                     (Ring, {"R": 3, "r": 0.15}, 0, "len", 0),
    "ring R=4 r=.12":                     (Ring, {"R": 4, "r": 0.12}, 0, "len", 0),
    "walk r=.1 +-1,2":                    (Walk, {"r": 0.1}, 0, "len", 0),
    "alt2 q=.55":                         (Alt2, {"q": 0.55}, 0, "len", 0),
}

KEYS = G.KEYS + ["O_f9_z", "E_f9_z"]


def run(nsim, seed=23):
    rng = np.random.default_rng(seed)
    real = A.fp(A.real_words(), nperm=300, rng=np.random.default_rng(1))
    res = {}
    for nm, (cls, kw, dg, md, op) in MODELS.items():
        fs = [A.fp(generate2(rng, cls, kw, "shuf", dg, md, 12, op), nperm=60, rng=rng) for _ in range(nsim)]
        res[nm] = {k: (float(np.mean([f[k] for f in fs])), float(np.std([f[k] for f in fs])) + 1e-9) for k in KEYS}
        res[nm]["_D"] = float(np.mean([((real[k] - res[nm][k][0]) / res[nm][k][1]) ** 2 for k in KEYS]))
        print(f"  {nm:40s} joint {res[nm]['_D']:7.2f}", file=sys.stderr, flush=True)
    names = sorted(res, key=lambda m: res[m]["_D"])
    print(f"{nsim} simulated texts per model, plaintext English shuffled in blocks of 17 words; null 60 deals per text")
    for nm in names: print(f"{nm:40s} joint {res[nm]['_D']:7.2f}")
    print()
    for nm in names:
        print(f"== {nm}   (joint {res[nm]['_D']:.2f})")
        for k in KEYS:
            mu, sd = res[nm][k]; print(f"   {k:14s} real {real[k]:8.2f}   model {mu:8.2f} +- {sd:6.2f}   z {(real[k] - mu) / sd:+6.2f}")


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 20)
