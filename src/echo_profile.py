"""Does the echo follow English?  Rate of equal runes five apart by word length and by place,
for English words (Emerson, token-weighted, rune spelling and letter spelling), next to the
cipher text.  If the echo comes from English repeats, its excess over chance should be largest
where English has most repeats."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
from words2 import word_spans2, text_words, rune_spell, plain_spell
TW = text_words(os.path.join(os.path.dirname(__file__), "..", "data", "texts", "emerson_essays1.txt"))
def prof(words):
    byL = {}; byJ = {}
    for r in words:
        L = len(r)
        for j in range(L - 5):
            m = int(r[j] == r[j + 5])
            a = byL.setdefault(min(L, 13), [0, 0]); a[0] += m; a[1] += 1
            b = byJ.setdefault(min(j, 5), [0, 0]); b[0] += m; b[1] += 1
    return byL, byJ
cw = []
for k in range(7, 16):
    c = lp.idx(S[k])
    for a, b in word_spans2(S[k]): cw.append(c[a:b])
C = prof(cw); R = prof([rune_spell(w) for w in TW]); P = prof([plain_spell(w) for w in TW])
print("word length:  cipher % (pairs)   English runes %   English letters %")
xs = []; ys = []; ws = []
for L in range(6, 14):
    c = C[0].get(L, [0, 0]); r = R[0].get(L, [0, 1]); p = P[0].get(L, [0, 1])
    print(f"   {L if L < 13 else '13+':>3}        {100 * c[0] / max(c[1], 1):5.2f} ({c[1]:4d})       {100 * r[0] / r[1]:5.2f}             {100 * p[0] / p[1]:5.2f}")
    if c[1] > 50: xs.append(r[0] / r[1]); ys.append(c[0] / c[1]); ws.append(c[1])
print("place of the first rune:")
for j in range(0, 6):
    c = C[1].get(j, [0, 0]); r = R[1].get(j, [0, 1]); p = P[1].get(j, [0, 1])
    print(f"   {j if j < 5 else '5+':>3}        {100 * c[0] / max(c[1], 1):5.2f} ({c[1]:4d})       {100 * r[0] / r[1]:5.2f}             {100 * p[0] / p[1]:5.2f}")
# weighted regression of the cipher rate on the English rate over word lengths
xs, ys, ws = map(np.array, (xs, ys, ws))
xm = np.average(xs, weights=ws); ym = np.average(ys, weights=ws)
slope = (ws * (xs - xm) * (ys - ym)).sum() / (ws * (xs - xm) ** 2).sum()
se = np.sqrt((1 / 29 * 28 / 29) / (ws * (xs - xm) ** 2).sum())
print(f"cipher rate against English rate over word lengths: slope {slope:.2f} +- {se:.2f} (0 = unrelated, about 0.5 = English diluted by half)")
