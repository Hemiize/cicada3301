"""Independent audit, part 5: is the even-word echo shaped like English?  Lag-5 equality rate by word
length and by place, English reference vs even-sum and odd-sum words.  Output: audit_lenprofile.txt"""
import sys
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, "C:/Claude/cicada3301/src")
import cumsum_key as CK, agx_lib
from scipy import stats as st
N = 29
out = []
def pr(*a):
    s = " ".join(str(x) for x in a); print(s); out.append(s)
Ly = CK.layout(); c = Ly["c"].astype(int); wi = Ly["w"] - Ly["w"][0]
L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; beta = np.add.reduceat(c, first) % 2
toks = agx_lib.english_tokens()
def rates(words):
    byL = {}; byJ = {}
    for x in words:
        l = len(x)
        for j in range(5, l):
            e = x[j] == x[j-5]
            a = byL.setdefault(min(l, 12), [0, 0]); a[0] += e; a[1] += 1
            b = byJ.setdefault(min(j, 9), [0, 0]); b[0] += e; b[1] += 1
    return byL, byJ
eL, eJ = rates(toks)
lw = [c[first[q]:first[q]+L[q]] for q in range(len(L))]
vL, vJ = rates([x for x, b in zip(lw, beta) if b == 0])
oL, oJ = rates([x for x, b in zip(lw, beta) if b == 1])
pr("lag-5 equality rate by word length (12 = 12+): English | even-sum hits/pairs | odd-sum hits/pairs | even-sum expected if all pairs at English rate")
chi = 0; dof = 0
for l in sorted(eL):
    er = eL[l][0] / eL[l][1]; vh, vt = vL.get(l, [0, 0]); oh, ot = oL.get(l, [0, 0])
    ex = vt * er; chi += (vh - ex) ** 2 / max(ex, 1e-9); dof += 1
    pr(f"   L {l:2d}: English {er*100:5.2f}%  even {vh:3d}/{vt:4d}  odd {oh:3d}/{ot:4d}  expected even {ex:5.1f}")
pr(f"   even-sum vs English-rate shape: chi2 {chi:.1f} on {dof} cells, p {st.chi2.sf(chi, dof):.3f}")
pr("by place of the later rune (9 = 9+):")
chi = 0; dof = 0
for j in sorted(eJ):
    er = eJ[j][0] / eJ[j][1]; vh, vt = vJ.get(j, [0, 0]); ex = vt * er; chi += (vh - ex) ** 2 / max(ex, 1e-9); dof += 1
    pr(f"   place {j}: English {er*100:5.2f}%  even {vh:3d}/{vt:4d} (expected {ex:5.1f})  odd {oJ.get(j,[0,0])[0]}/{oJ.get(j,[0,0])[1]}")
pr(f"   even-sum vs English-rate shape by place: chi2 {chi:.1f} on {dof} cells, p {st.chi2.sf(chi, dof):.3f}")
open("C:/Claude/cicada3301/audit_lenprofile.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
