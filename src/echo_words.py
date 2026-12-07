import sys
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np, lp, cumsum_key as CK
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]; sec = Ly["sec"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L)
rows = []
for k in range(nw):
    x = c[first[k]:first[k] + L[k]]
    e = [i for i in range(len(x) - 5) if x[i] == x[i + 5]]
    if len(e) >= 2:
        rows.append((k, int(sec[first[k]]), "-".join(lp.LAT[v] for v in x), e, [i for i in range(len(x) - 1) if x[i] == x[i + 1]]))
print(len(rows), "words with two or more five-apart equal pairs:")
for r in rows: print(f"  word {r[0]} (sec {r[1]}): {r[2]}   echo at places {r[3]}  doubles at {r[4]}")
# how many words have k echo pairs, against a null that shuffles runes inside each word (keeps the word's runes)
rng = np.random.default_rng(4)
def cnt(arr):
    h = np.zeros(6, int)
    for k in range(nw):
        if L[k] < 6: continue
        x = arr[first[k]:first[k] + L[k]]; h[min(int((x[:-5] == x[5:]).sum()), 5)] += 1
    return h
real = cnt(c); nul = []
for _ in range(300):
    a = c.copy()
    for k in range(nw):
        if L[k] >= 6: a[first[k]:first[k] + L[k]] = rng.permutation(a[first[k]:first[k] + L[k]])
    nul.append(cnt(a))
nul = np.array(nul)
print("words (6+ runes) by number of five-apart equal pairs 0..5+:", real.tolist())
print("   runes shuffled inside each word: ", np.round(nul.mean(0), 1).tolist(), "sd", np.round(nul.std(0), 1).tolist())
