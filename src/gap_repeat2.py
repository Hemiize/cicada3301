"""Gap 2, second step: decode around the repeated pair for every skip pair that fits it.
Section 13 from offset 28 forwards (20 runes), section 15 from the pair backwards (20 runes up
to the end), key values from the stream at the fitting skips, three ways (c - k, c + k, k - c);
score: mean bigram log-likelihood per rune.  Reference: the same decode at random skips."""
import sys, os, io
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
class _Q(io.StringIO):
    def reconfigure(self, **k): pass
_o = sys.stdout; sys.stdout = _Q()
import shift_sweep as SS
import gap_repeat as GR
sys.stdout = _o
import lp, cumsum_key as CK
N = 29
Ly = CK.layout(); c = Ly["c"].astype(int); sec = Ly["sec"]
c13 = c[sec == 13]; c15 = c[sec == 15]; LOGA = SS.LOGA.astype(float)
rng = np.random.default_rng(8)
W = 20


def sc(p): return float(LOGA[p[:-1], p[1:]].mean())


def dec(x, k, mode): return (x - k) % N if mode == 0 else (x + k) % N if mode == 1 else (k - x) % N


def both(st, s13, s15):
    out = []
    for mode in range(3):
        a = dec(c13[28:28 + W], st[28 + s13:28 + s13 + W], mode)
        e = 3310 + 6 + s15; b = dec(c15[3316 - W:], st[e - W:e], mode)
        out.append((sc(a), sc(b), mode, a, b))
    return out


ref = []
st = np.asarray(SS.STREAMS["phi(n)"])
for _ in range(3000):
    for r in both(st, int(rng.integers(0, 1000)), int(rng.integers(0, 1000))): ref += [r[0], r[1]]
ref = np.array(ref); print(f"reference, random skips: mean score {ref.mean():.3f} +- {ref.std():.3f}, best of {len(ref)}: {ref.max():.3f}")
eng = np.concatenate([x for x in __import__('agx_lib').english_tokens()[:3000]]).astype(int)
es = np.array([sc(eng[i:i + W]) for i in range(0, len(eng) - W, W)]); print(f"English runs of {W} runes (words joined): {es.mean():.3f} +- {es.std():.3f}")
best = []
for name, st in SS.STREAMS.items():
    st = np.asarray(st); A = GR.countA(st)
    if A is None or len(A) > 300 or not A: continue
    for (s13, s15, i1, i2) in A:
        for r in both(st, s13, s15): best.append((max(r[0], r[1]), r[0], r[1], name, s13, s15, r[2], r[3], r[4]))
best.sort(key=lambda t: -t[0]); print(f"fitting skip pairs decoded: {len(best) // 3} pairs, {len(best)} decodes; the best ten:")
for b in best[:10]:
    print(f"   {b[0]:.3f}  ({b[1]:.3f} / {b[2]:.3f})  {b[3]:22s} skips {b[4]:3d}, {b[5]:3d} mode {b[6]}:  {lp.to_latin(b[7])}  |  {lp.to_latin(b[8])}")
