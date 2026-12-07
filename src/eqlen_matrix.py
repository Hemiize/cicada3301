"""Equal-length pairs up to five words apart: agreements between place j of the earlier word and
place k of the later word, full matrix j, k = 0..5, for odd-odd, even-even, odd-then-even and
even-then-odd pairs.  Cell = agreements / flat expectation.  Is (0, 0) of odd-odd the only hole?"""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
N = 29; K = 5; M = 6
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L); ws = np.add.reduceat(c, first); beta = ws % 2
for name, ba, bb in (("odd-odd", 1, 1), ("even-even", 0, 0), ("odd then even", 1, 0), ("even then odd", 0, 1)):
    A = np.zeros((M, M)); T = np.zeros((M, M))
    for d in range(1, K + 1):
        for a in range(nw - d):
            b = a + d
            if L[a] != L[b] or beta[a] != ba or beta[b] != bb: continue
            xa = c[first[a]:first[a] + min(L[a], M)]; xb = c[first[b]:first[b] + min(L[b], M)]
            e = xa[:, None] == xb[None, :]; A[:len(xa), :len(xb)] += e; T[:len(xa), :len(xb)] += 1
    print(f"{name}, equal length, up to {K} words apart: agreements / flat expectation (rows = place in the earlier word, columns = place in the later word)")
    for j in range(M):
        print("   " + "  ".join(f"{int(A[j, k]):3d}/{T[j, k] / N:5.1f}" for k in range(M)))
