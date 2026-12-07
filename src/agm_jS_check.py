"""Self-keyed by-product family: alphabet index = (place * S) mod 10 (or mod 2m with 5 | m) gives period 5
for even S and period 10 for odd S.  Side effects it must have: words with S = 0 mod 10 use one alphabet
(equal runes at every distance, doubles at the English rate), words with S = 5 mod 10 alternate two
alphabets (echo at distances 2 and 4).  Counts by class of S mod 10 at distances 1..5."""
import sys, os; sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cumsum_key as CK
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L)
words = [c[first[i]:first[i] + L[i]] for i in range(nw)]; S = np.array([x.sum() for x in words])
for m in (10, 20, 30):
    print(f"S mod {m}:")
    for r in range(0, m, 5 if m == 10 else 5):
        sel = [x for x, s in zip(words, S) if s % m == r]
        row = []
        for d in range(1, 6):
            e = sum(int((x[d:] == x[:-d]).sum()) for x in sel if len(x) > d); n = sum(len(x) - d for x in sel if len(x) > d)
            row.append(f"d{d} {e}/{n} ({100*e/max(n,1):.1f}%)")
        print(f"   r={r:2d} ({len(sel)} words): " + "  ".join(row))
