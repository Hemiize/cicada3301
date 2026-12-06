"""Within-word coincidences by word length and distance: is the echo 'distance 5' for every word
length, or a distance that depends on the length (half the word, length minus something)?
Rate x 29 (1.00 = chance), with the number of pairs; cells with fewer than 60 pairs are left out."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from solved import S
from words2 import word_spans2
CW = []
for k in range(7, 16):
    c = np.array(lp.idx(S[k])); CW += [c[a:b] for a, b in word_spans2(S[k])]
print("length  words " + " ".join(f"   lag {l:<2d}    " for l in range(1, 10)))
best = []
for L in range(3, 15):
    ws = [w for w in CW if (len(w) == L if L < 14 else len(w) >= 14)]
    row = f"{L if L < 14 else '14+':>5}  {len(ws):5d} "
    for lag in range(1, 10):
        a = [w[:-lag] for w in ws if len(w) > lag]
        if not a or sum(len(x) for x in a) < 60:
            row += "             "; continue
        a = np.concatenate(a); b = np.concatenate([w[lag:] for w in ws if len(w) > lag])
        r = np.mean(a == b) * 29; z = (r - 1) / np.sqrt(28 / len(a))
        row += f" {r:4.2f} ({len(a):4d}) "
        if lag > 1: best.append((z, L, lag, r, len(a)))
    print(row)
best.sort(reverse=True)
print("largest z (lag 2 and more): " + "; ".join(f"length {L} lag {lag}: {r:.2f} x chance, {n} pairs, z {z:+.1f}" for z, L, lag, r, n in best[:6]))
print("smallest z: " + "; ".join(f"length {L} lag {lag}: {r:.2f}, {n} pairs, z {z:+.1f}" for z, L, lag, r, n in best[-4:]))
# from the word end: lag measured between place j from the start and place j from the end etc.
print("mirror pairs (place j from the start = place j from the end), by j:")
for j in range(0, 5):
    a = np.array([w[j] for w in CW if len(w) > 2 * j + 1]); b = np.array([w[-1 - j] for w in CW if len(w) > 2 * j + 1])
    print(f"  j = {j}: {np.mean(a == b) * 29:.2f} x chance ({len(a)} words)")
