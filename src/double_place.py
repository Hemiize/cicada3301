import sys, os
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np, lp, cumsum_key as CK
from words2 import text_words, plain_spell, rune_spell
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]; j = Ly["j"].astype(int)
eq = c[1:] == c[:-1]; pl = j[1:]
print("doubles by place of the second rune (0 = first rune of a word, pair straddles the break):")
for p in range(0, 12):
    m = pl == p; print(f"  place {p}: {int(eq[m].sum())}/{int(m.sum())} = {100 * eq[m].sum() / m.sum():.2f} %")
m = pl >= 5; print(f"  places 5+: {int(eq[m].sum())}/{int(m.sum())} = {100 * eq[m].sum() / m.sum():.2f} %;  places 1-4: {int(eq[(pl >= 1) & (pl <= 4)].sum())}/{int(((pl >= 1) & (pl <= 4)).sum())}")
# in-word equal-rune rate at distance 5 for several texts, letters and runes
def rate(words, d):
    k = n = 0
    for x in words:
        for i in range(len(x) - d):
            n += 1; k += x[i] == x[i + d]
    return 100 * k / max(n, 1), n
import solved, re
res = solved.run(); txt = " ".join(t for kk, (nm, sk, t, cov) in sorted(res.items()))
sets = {"read pages": re.findall(r"[A-Z]+", txt.upper())}
for name, rel in (("Emerson", "data/texts/emerson_essays1.txt"), ("Mabinogion", "downloads/mabinogion/pg5160.txt"), ("Blake Marriage", "downloads/blake_marriage/pg45315.txt"), ("Blake Songs", "downloads/blake_songs/pg1934.txt")):
    sets[name] = text_words(os.path.join("C:/Claude/cicada3301", rel))
print("in-word equal runes d apart, per cent (d = 1..8):")
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]
CW = [tuple(c[first[k]:first[k] + L[k]]) for k in range(len(L))]
print("  unread:", " ".join(f"{rate(CW, d)[0]:.2f}" for d in range(1, 9)))
for nm, ws in sets.items():
    for sn, sp in (("letters", plain_spell), ("runes", rune_spell)):
        X = []
        for x in ws:
            try: X.append(tuple(sp(x)))
            except Exception: pass
        print(f"  {nm}, {sn}:", " ".join(f"{rate(X, d)[0]:.2f}" for d in range(1, 9)), f"  (pairs at d=5: {rate(X, 5)[1]})")
