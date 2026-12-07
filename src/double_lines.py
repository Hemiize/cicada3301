import sys
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np, cumsum_key as CK
Ly = CK.layout(); c = Ly["c"].astype(int); sec = Ly["sec"]; ln = Ly["ln"]; cl = Ly["cl"]; w = Ly["w"]; n = len(c)
print("keys in layout:", list(Ly.keys()) if isinstance(Ly, dict) else type(Ly))
eq = c[1:] == c[:-1]
same_sec = sec[1:] == sec[:-1]
for nm, m in (("across a line end", (ln[1:] != ln[:-1]) & same_sec), ("across a sentence end", (cl[1:] != cl[:-1]) & same_sec), ("across a section end", ~same_sec),
              ("across a word break inside a line", (w[1:] != w[:-1]) & (ln[1:] == ln[:-1]) & same_sec), ("inside a word, across a line end", (w[1:] == w[:-1]) & (ln[1:] != ln[:-1]))):
    a, b = int((eq & m).sum()), int(m.sum())
    print(f"doubles {nm}: {a}/{b} = {100*a/max(b,1):.2f} %  (chance {b/29:.1f}, at the overall rate {b*0.00664:.1f})")
# first rune of a line equals first rune of the previous line / last rune of the line equals last of the previous: vertical neighbours
first = np.r_[True, (ln[1:] != ln[:-1]) | ~same_sec]; idx = np.where(first)[0]; L = np.diff(np.r_[idx, n])
print("lines:", len(idx), "mean length", L.mean().round(1))
# vertical: rune at column k of line t and line t+1
tot = eqv = 0; bycol = {}
for t in range(len(idx) - 1):
    if sec[idx[t]] != sec[idx[t + 1]]: continue
    m = min(L[t], L[t + 1]); a = c[idx[t]:idx[t] + m]; b = c[idx[t + 1]:idx[t + 1] + m]
    tot += m; eqv += int((a == b).sum())
print(f"vertical neighbours (same column, next line, by rune count): {eqv}/{tot} = {100*eqv/tot:.2f} % (chance 3.45 %, z {(eqv - tot/29)/np.sqrt(tot/29*28/29):+.1f})")
for sh in (-2, -1, 1, 2):
    tot = eqv = 0
    for t in range(len(idx) - 1):
        if sec[idx[t]] != sec[idx[t + 1]]: continue
        a = c[idx[t]:idx[t] + L[t]]; b = c[idx[t + 1]:idx[t + 1] + L[t + 1]]
        for k in range(len(a)):
            if 0 <= k + sh < len(b): tot += 1; eqv += a[k] == b[k + sh]
    print(f"   diagonal neighbours, shift {sh:+d}: {eqv}/{tot} = {100*eqv/tot:.2f} % (z {(eqv - tot/29)/np.sqrt(tot/29*28/29):+.1f})")
