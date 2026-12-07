"""Indicator inside the word?  If the rune at place a of a word chose the alphabet used at place b (any
tableau), two words with the same rune at a would share the alphabet at b, and would agree there as often as
English words do at one place (about 6-7 %) instead of 1 in 29.  For all place pairs a, b (0-5 from the start,
1-3 from the end), by kind of word: agreement at b among word pairs that agree at a, against all word pairs.
z from the binomial; places next to each other are left out when the doubles rule touches them.
Control: Emerson in the real layout, five fresh alphabets per word picked by the first cipher rune.
Output: indicator_test.txt"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, cumsum_key as CK, agx_lib
rng = np.random.default_rng(12)
Ly = CK.layout(); c = Ly["c"].astype(int); n = len(c); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; NW = len(L)
PLACES = [("p0", 0), ("p1", 1), ("p2", 2), ("p3", 3), ("p4", 4), ("p5", 5), ("last", -1), ("last-1", -2), ("last-2", -3)]


def grid(x, Lx, firstx, minlen=4):
    """runes at the named places for every word of at least minlen runes (else -1)"""
    G = np.full((len(Lx), len(PLACES)), -1); J = np.full((len(Lx), len(PLACES)), -1)
    for k in range(len(Lx)):
        if Lx[k] < minlen: continue
        for q, (nm, p) in enumerate(PLACES):
            j = p if p >= 0 else Lx[k] + p
            if 0 <= j < Lx[k]:
                G[k, q] = x[firstx[k] + j]; J[k, q] = j
    return G, J


def scan(GJ, sel):
    """for place pairs (a, b): agreement at b given agreement at a, over all pairs of selected words"""
    res = []
    Gs = GJ[0][sel]; Js = GJ[1][sel]
    for a in range(len(PLACES)):
        for b in range(len(PLACES)):
            if a == b: continue
            ok = (Gs[:, a] >= 0) & (Gs[:, b] >= 0) & (np.abs(Js[:, a] - Js[:, b]) >= 2)      # distinct places, not neighbours (doubles rule)
            A = Gs[ok, a]; B = Gs[ok, b]
            if len(A) < 50: continue
            # pairs agreeing at a: sum over classes of C(n,2); agreeing at both: joint classes
            ca = np.bincount(A, minlength=29).astype(float); na = (ca * (ca - 1) / 2).sum()
            cab = np.bincount(A * 29 + B, minlength=841).astype(float); nab = (cab * (cab - 1) / 2).sum()
            cb = np.bincount(B, minlength=29).astype(float); pb = (cb * (cb - 1) / 2).sum() / (len(B) * (len(B) - 1) / 2)
            exp = na * pb
            res.append(((nab - exp) / np.sqrt(exp), PLACES[a][0], PLACES[b][0], int(nab), exp))
    return res


beta = np.add.reduceat(c, first) % 2
G = grid(c, L, first)
out = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "indicator_test.txt"), "w", encoding="utf-8")
def P(*a):
    s = " ".join(str(x) for x in a); print(s); out.write(s + "\n")
for nm, sel in (("even-sum words", beta == 0), ("odd-sum words", beta == 1), ("all words", np.ones(NW, bool))):
    r = scan(G, sel); zs = np.array([x[0] for x in r]); r.sort(reverse=True)
    P(f"{nm}: {len(r)} place pairs, z mean {zs.mean():+.2f}, sd {zs.std():.2f}")
    P("   largest: " + "; ".join(f"{a}->{b} {nab} vs {e:.0f} (z {z:+.1f})" for z, a, b, nab, e in r[:6]))
    P("   smallest: " + "; ".join(f"{a}->{b} {nab} vs {e:.0f} (z {z:+.1f})" for z, a, b, nab, e in r[-3:]))
# control: English into the real layout; alphabets of each word chosen by its first cipher rune
tok = agx_lib.english_tokens()
byL = {}
for t in tok: byL.setdefault(len(t), []).append(t)
T = np.array([[[rng.permutation(29) for _ in range(29)] for _ in range(5)]])[0]      # T[j][indicator] = alphabet
T0 = rng.permutation(29)
x = np.empty(n, int)
for k in range(NW):
    p = byL[L[k]][rng.integers(len(byL[L[k]]))] if L[k] in byL else rng.integers(0, 29, L[k])
    ind = int(rng.integers(29)); cw = [ind]                      # first rune: a free indicator
    for j in range(1, L[k]):
        cw.append(int(T[j % 5][ind][p[j]]))
    x[first[k]:first[k] + L[k]] = cw
Gc = grid(x, L, first); r = scan(Gc, np.ones(NW, bool)); r.sort(reverse=True)
P("control (first rune is an indicator that picks the alphabets of the other places): " + "; ".join(f"{a}->{b} z {z:+.1f}" for z, a, b, nab, e in r[:5]))
