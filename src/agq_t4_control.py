"""T4 (control part, fixed) and T5.
T4: odd-sum words of equal length >= 3: agreement at places 1.. for equal vs different first rune (any distance).
    Control: odd-sum words replaced by English words of the same length whose places >= 1 use five alphabets
    chosen by (length, random indicator rune at place 0).  Lengths missing from the English pool: random runes.
T5: 'address/cache' reading of fact 7: if (length, first rune) addresses a key slot that expires after about five
    words, pairs of odd-sum words with the same (length, first rune) just outside the window should agree at places
    >= 1 more often.  Agreement at places 1.. by text distance bins, same vs different first rune.
    Control: planted text where the slot (length, indicator) keeps its key for 30 words."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cumsum_key as CK, agx_lib

OUT = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "agq_t4_control.txt"), "w", encoding="utf-8")
def P(*a):
    s = " ".join(str(x) for x in a); print(s); OUT.write(s + "\n"); OUT.flush()
N = 29
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L)
ws = np.add.reduceat(c, first); beta = ws % 2
rng = np.random.default_rng(5)
words = [c[first[q]:first[q] + L[q]] for q in range(nw)]
tok = agx_lib.english_tokens()
bylen = {}
for x in tok: bylen.setdefault(len(x), []).append(x)

def t4(wds, bins=((1, 5), (6, 15), (16, 50), (51, 10 ** 6), (1, 10 ** 6))):
    res = {b: [0, 0, 0, 0] for b in bins}
    odd = np.flatnonzero((beta == 1) & (L >= 3))
    for i, a in enumerate(odd):
        for b_ in odd[i + 1:]:
            if L[b_] != L[a]: continue
            d = b_ - a; x, y = wds[a], wds[b_]; ag = int((x[1:] == y[1:]).sum()); s = x[0] == y[0]
            for lo, hi in bins:
                if lo <= d <= hi:
                    r = res[(lo, hi)]
                    if s: r[0] += ag; r[1] += L[a] - 1
                    else: r[2] += ag; r[3] += L[a] - 1
    for (lo, hi), (sa, sn, da, dn) in res.items():
        p = da / dn; z = (sa / max(sn, 1) - p) / np.sqrt(p * (1 - p) / max(sn, 1))
        P(f"     d {lo}-{hi if hi < 10**6 else 'end'}: same first rune {sa}/{sn} ({100 * sa / max(sn, 1):.2f} %), different {da}/{dn} ({100 * p:.2f} %), z {z:+.2f}")

def planted(expire):
    ctl = list(words); slot = {}
    for q in np.flatnonzero(beta == 1):
        pool = bylen.get(L[q])
        x = pool[rng.integers(len(pool))] if pool else rng.integers(N, size=L[q])
        ind = int(rng.integers(N)); key = (L[q], ind)
        if key not in slot or q - slot[key][0] > expire: slot[key] = (q, [rng.permutation(N) for _ in range(5)])
        al = slot[key][1]
        ctl[q] = np.r_[ind, [al[j % 5][v] for j, v in enumerate(x[1:])]].astype(int)
    return ctl
P("T4/T5 real text, odd-sum words of equal length >= 3, agreement at places 1.. :")
t4(words)
P("control A: (length, indicator) selects a fixed key for the whole text:")
t4(planted(10 ** 6))
P("control B: slot key renewed when unused for more than 30 words:")
t4(planted(30))
OUT.close()
