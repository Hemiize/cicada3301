import sys
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, lp, cumsum_key as CK
Ly = CK.layout(); c = Ly["c"].astype(int); n = len(c); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; ws = np.add.reduceat(c, first); pos = np.arange(n) - first[wi]
cs = np.r_[0, np.cumsum(c)]
def seg(a, b):  # sum c[a:b]
    return cs[b] - cs[a]
for d in (5,):
    i = np.arange(n - d); ok = wi[i] == wi[i + d]; i = i[ok]
    eq = c[i] == c[i + d]
    st = first[wi[i]]; en = st + L[wi[i]]
    pre = seg(st, i) % 2; bet = seg(i + 1, i + d) % 2; suf = seg(i + d + 1, en) % 2
    tot = ws[wi[i]] % 2
    print("lag", d, "pairs", len(i), "equal", eq.sum())
    print("by parity of (prefix, between, suffix): equal / pairs")
    for a in (0, 1):
        for b in (0, 1):
            for s in (0, 1):
                m = (pre == a) & (bet == b) & (suf == s)
                print(f"  pre {a} bet {b} suf {s}: {eq[m].sum():3d}/{m.sum():4d} = {100*eq[m].mean():5.2f} %   total parity (if equal) {(a+b+s)%2}")
    for nm, v in (("between", bet), ("prefix", pre), ("suffix", suf), ("prefix+between", (pre + bet) % 2), ("between+suffix", (bet + suf) % 2), ("prefix+suffix", (pre + suf) % 2), ("all three", (pre + bet + suf) % 2)):
        print(f"  {nm:16s} even {eq[v==0].sum():3d}/{(v==0).sum():4d} ({100*eq[v==0].mean():.2f} %)  odd {eq[v==1].sum():3d}/{(v==1).sum():4d} ({100*eq[v==1].mean():.2f} %)")
    # words of exactly 6 runes versus longer
    for lab, m in (("L=6", L[wi[i]] == 6), ("L=7", L[wi[i]] == 7), ("L=8", L[wi[i]] == 8), ("L>=9", L[wi[i]] >= 9)):
        o = (pre + bet + suf) % 2
        print(f"  {lab}: other-runes even {eq[m & (o==0)].sum()}/{(m & (o==0)).sum()}  odd {eq[m & (o==1)].sum()}/{(m & (o==1)).sum()}   | between even {eq[m & (bet==0)].sum()}/{(m & (bet==0)).sum()}  odd {eq[m & (bet==1)].sum()}/{(m & (bet==1)).sum()}")
    # mod 4 of the whole word, by position of the pair
    t4 = ws[wi[i]] % 4
    print("  whole-word sum mod 4:", [f"{eq[t4==k].sum()}/{(t4==k).sum()}" for k in range(4)])
    t8 = ws[wi[i]] % 8
    print("  whole-word sum mod 8:", [f"{eq[t8==k].sum()}/{(t8==k).sum()}" for k in range(8)])
    # is the pair rune itself odd or even?
    for k in (0, 1):
        m = (c[i] % 2 == k)
        o = (pre + bet + suf) % 2
        print(f"  first rune of pair {'even' if k==0 else 'odd'}: other-runes even {eq[m&(o==0)].sum()}/{(m&(o==0)).sum()}  odd {eq[m&(o==1)].sum()}/{(m&(o==1)).sum()}")
