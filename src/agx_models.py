"""agx: concrete enciphering mechanisms, simulated on English, scored against the sharing fingerprint.
Every model: English words (letter spelling, Emerson + Mabinogion) -> cipher words.  Common frame
(from agm_gen_sim M1): an 'A' encipherment with five place alphabets (place j uses alphabet j mod 5,
which gives the five-apart echo); if the A word comes out with an odd index sum it is replaced by
random runes redrawn until the sum is odd ('B' word).  A doubles rule redraws a rune equal to the
rune before with probability 0.81.  The models differ in where the A alphabets come from.
usage: agx_models.py [nsim] [calib]"""
import sys, os
sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, agx_lib as A

NW = 2896
TOK = A.english_tokens()


def new_alph(rng): return rng.permutation(29)


# ------------------------------------------------------------------ plaintext variants
def plain(rng, mode):
    s0 = int(rng.integers(0, len(TOK) - 3 * NW))
    if mode == "prose":
        return TOK[s0:s0 + NW]
    if mode == "shuf":
        ws = TOK[s0:s0 + NW]; out = []
        for b in range(0, NW, 17):
            blk = ws[b:b + 17]; out += [blk[i] for i in rng.permutation(len(blk))]
        return out
    if mode == "dedup":   # no word repeats within the last 40 words (repeats skipped)
        out = []; i = s0; recent = []
        while len(out) < NW:
            t = TOK[i]; key = t.tobytes(); i += 1
            if key in recent: continue
            out.append(t); recent.append(key); recent = recent[-40:]
        return out
    raise ValueError(mode)


# ------------------------------------------------------------------ key sources for A words
class Fresh:
    """control: new alphabets for every A word"""
    def __init__(s, rng, **k): s.r = rng
    def get(s, L, nt, na): return [new_alph(s.r) for _ in range(5)]


class Seg:
    """whole key shared inside a share f of stretches of 10 A words (agm KeyStream)"""
    def __init__(s, rng, f=0.25, size=10): s.r = rng; s.f = f; s.size = size; s.left = 0
    def get(s, L, nt, na):
        if s.left == 0:
            s.left = s.size; s.sh = s.r.random() < s.f; s.Ak = [new_alph(s.r) for _ in range(5)]
        s.left -= 1
        return s.Ak if s.sh else [new_alph(s.r) for _ in range(5)]


class Sticky:
    """each place keeps its alphabet with probability q per A word (per='A') or per text word
    (per='T'), independently of the other places"""
    def __init__(s, rng, q=0.5, per="A"):
        s.r = rng; s.q = q; s.per = per; s.Ak = [new_alph(rng) for _ in range(5)]; s.last = 0
    def step(s, n):
        for _ in range(n):
            for j in range(5):
                if s.r.random() > s.q: s.Ak[j] = new_alph(s.r)
    def get(s, L, nt, na):
        if s.per == "A": s.step(1)
        else: s.step(nt - s.last); s.last = nt
        return list(s.Ak)


class LenCons(Sticky):
    """sticky place alphabets that a word length may use only once: if a word of the same length
    already used the current alphabet of place j, place j gets a new alphabet"""
    def __init__(s, rng, q=0.5, per="A"):
        super().__init__(rng, q, per); s.used = [set() for _ in range(5)]
    def step(s, n):
        for _ in range(n):
            for j in range(5):
                if s.r.random() > s.q: s.Ak[j] = new_alph(s.r); s.used[j] = set()
    def get(s, L, nt, na):
        Ak = super().get(L, nt, na)
        for j in range(min(L, 5)):
            if L in s.used[j]: s.Ak[j] = new_alph(s.r); s.used[j] = set()
            s.used[j].add(L)
        return list(s.Ak)


class Index:
    """alphabet of place j = K_j[ n // m + a*L + b*(j+1)*L ]  (K_j a stream of independent random
    alphabets, n = A-word counter); with probability 1 - s a word takes fresh alphabets instead"""
    def __init__(s, rng, a=1, b=0, m=1, sh=1.0):
        s.r = rng; s.a = a; s.b = b; s.m = m; s.sh = sh; s.K = [dict() for _ in range(5)]
    def get(s, L, nt, na):
        if s.r.random() > s.sh: return [new_alph(s.r) for _ in range(5)]
        out = []
        for j in range(5):
            ix = na // s.m + s.a * L + s.b * (j + 1) * L
            if ix not in s.K[j]: s.K[j][ix] = new_alph(s.r)
            out.append(s.K[j][ix])
        return out


class EndPlace(Sticky):
    """sticky alphabets chosen by place counted from the word end"""
    end = True


class GrowWord:
    """'later word one rune longer' idea: the key of an A word is kept for the next A word only if
    that word is longer (each place j separately with prob q), else fresh"""
    def __init__(s, rng, q=0.5): s.r = rng; s.q = q; s.Ak = [new_alph(rng) for _ in range(5)]; s.Lp = 0
    def get(s, L, nt, na):
        for j in range(5):
            if not (L > s.Lp and s.r.random() < s.q): s.Ak[j] = new_alph(s.r)
        s.Lp = L
        return list(s.Ak)


class StickyPL:
    """sticky alphabets kept per (place, word length): each (j, L) cell keeps its alphabet with
    probability q per A word"""
    def __init__(s, rng, q=0.6): s.r = rng; s.q = q; s.K = {}; s.t = {}; s.n = 0
    def get(s, L, nt, na):
        s.n += 1; out = []
        for j in range(5):
            k = (j, L)
            if k not in s.K or s.r.random() > s.q ** (s.n - s.t[k]): s.K[k] = new_alph(s.r)
            s.t[k] = s.n; out.append(s.K[k])
        return out


class Centre(Sticky):
    """sticky alphabets chosen by place counted from the word centre (j - L // 2)"""
    centre = True


class Slide:
    """key window: one stream of alphabets K; word w uses K[s_w + (j mod 5)]; s moves on by L_w - c
    (the window slides by the word's length minus a constant, so it can come back)"""
    def __init__(s, rng, c=4): s.r = rng; s.c = c; s.s = 0; s.K = {}
    def get(s, L, nt, na):
        out = []
        for j in range(5):
            ix = s.s + j
            if ix not in s.K: s.K[ix] = new_alph(s.r)
            out.append(s.K[ix])
        s.s += L - s.c
        return out


# ------------------------------------------------------------------ the generator
def generate(rng, keycls, kw, pmode="prose", dodge=0.0, dodge_win=12):
    """dodge: probability that a rune equal to the rune at the same place of the latest earlier word
    of the same length (any kind, at most dodge_win words back) is redrawn"""
    ks = keycls(rng, **kw); out = []; prev = -1; na = 0
    lastlen = {}
    for nt, p in enumerate(plain(rng, pmode)):
        L = len(p); Ak = ks.get(L, nt, na); na += 1
        end = getattr(ks, "end", False)
        pl = (L - 1 - np.arange(L)) if end else np.arange(L)
        if getattr(ks, "centre", False): pl = np.arange(L) - L // 2
        y = np.array([Ak[pl[j] % 5][p[j]] for j in range(L)])
        def finish(y):
            if dodge > 0 and L in lastlen and nt - lastlen[L][0] <= dodge_win:
                ref = lastlen[L][1]
                for j in range(L):
                    if y[j] == ref[j] and rng.random() < dodge: y[j] = (y[j] + rng.integers(1, 29)) % 29
            return A.dbl_rule(y, prev, rng)
        y = finish(y)
        if y.sum() % 2:
            while True:
                y = finish(rng.integers(0, 29, L))
                if y.sum() % 2: break
        out.append(y); prev = y[-1]; lastlen[L] = (nt, y)
    return out


MODELS = {
    "fresh (control)":               (Fresh, {}, "shuf", 0),
    "seg f=.25 (whole key) shuf":    (Seg, {"f": 0.25}, "shuf", 0),
    "sticky/A q=.60 prose":          (Sticky, {"q": 0.60}, "prose", 0),
    "sticky/A q=.55 shuf":           (Sticky, {"q": 0.55}, "shuf", 0),
    "sticky/A q=.60 dedup":          (Sticky, {"q": 0.60}, "dedup", 0),
    "sticky/T q=.60 prose":          (Sticky, {"q": 0.60, "per": "T"}, "prose", 0),
    "sticky/T q=.60 shuf":           (Sticky, {"q": 0.60, "per": "T"}, "shuf", 0),
    "lencons/A q=.95 shuf":          (LenCons, {"q": 0.95}, "shuf", 0),
    "lencons/T q=.95 shuf":          (LenCons, {"q": 0.95, "per": "T"}, "shuf", 0),
    "endplace/A q=.67 shuf":         (EndPlace, {"q": 0.67}, "shuf", 0),
    "centre/A q=.60 shuf":           (Centre, {"q": 0.60}, "shuf", 0),
    "sticky per (place,len) q=.6 shuf": (StickyPL, {"q": 0.6}, "shuf", 0),
    "index n/3-L (whole key) shuf":  (Index, {"a": -1, "b": 0, "m": 3}, "shuf", 0),
    "index n/3-(j+1)L shuf":         (Index, {"a": 0, "b": -1, "m": 3}, "shuf", 0),
    "index n-L shuf":                (Index, {"a": -1, "b": 0}, "shuf", 0),
    "slide by L-4 shuf":             (Slide, {"c": 4}, "shuf", 0),
    "growword q=1 shuf":             (GrowWord, {"q": 1.0}, "shuf", 0),
    "sticky/A q=.60 shuf + dodge .5": (Sticky, {"q": 0.60}, "shuf", 0.5),
}
KEYS = ["dbl", "e5even", "e5odd", "E_all_exc", "E_p0_exc", "E_p1_exc", "E_p2_exc", "E_p34_exc", "E_x1_exc", "E_x2_exc",
        "E_cond%", "E_d1_p0_z", "E_d2-5_p0_z", "E_d6-20_p0_z", "E_eqlen_z", "E_difflen_z", "E_dlen1_z", "O_eqlen_z", "O_all_z"]


def run(models, nsim, seed=11, out=None):
    rng = np.random.default_rng(seed)
    real = A.fp(A.real_words(), nperm=300, rng=np.random.default_rng(1))
    res = {}
    for nm, (cls, kw, pm, dg) in models.items():
        fs = [A.fp(generate(rng, cls, kw, pm, dg), nperm=60, rng=rng) for _ in range(nsim)]
        res[nm] = {k: (float(np.mean([f[k] for f in fs])), float(np.std([f[k] for f in fs])) + 1e-9) for k in KEYS}
        d = np.mean([((real[k] - res[nm][k][0]) / res[nm][k][1]) ** 2 for k in KEYS])
        res[nm]["_D"] = d
        print(f"  {nm:34s} joint mean sq z {d:8.2f}", file=sys.stderr, flush=True)
    names = sorted(res, key=lambda m: res[m]["_D"])
    print(f"{nsim} simulated texts per model (2,896 words each); null 60 deals per text; real: 300 deals")
    print("joint distance = mean over the statistics of ((real - model mean) / model sd)^2\n")
    for nm in names:
        print(f"{nm:34s} joint {res[nm]['_D']:8.2f}")
    print()
    for nm in names:
        print(f"== {nm}   (joint {res[nm]['_D']:.2f})")
        for k in KEYS:
            mu, sd = res[nm][k]; print(f"   {k:14s} real {real[k]:8.2f}   model {mu:8.2f} +- {sd:6.2f}   z {(real[k] - mu) / sd:+6.2f}")
    return res


if __name__ == "__main__":
    nsim = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    run(MODELS, nsim)
