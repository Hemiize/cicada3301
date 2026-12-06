import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
N = 29
lines = []   # (section, page, line no, runes)
for k in range(7, 16):
    for pi, page in enumerate(S[k].split('%')):
        for li, line in enumerate(page.split('/')):
            r = lp.idx(line)
            if len(r):
                lines.append((k, pi, li, np.array(r)))
L = np.array([len(r) for _, _, _, r in lines])
print(len(lines), "lines; length histogram:")
h = np.bincount(L)
print(" ".join(f"{i}:{h[i]}" for i in range(len(h)) if h[i]))
# coincidence excess per exact line length
print("\nper line length: lines, runes, pairs, coincidences, expected, z, IoC*29")
tot = 0
for ln in range(1, L.max() + 1):
    rs = [r for (_, _, _, r) in lines if len(r) == ln]
    if not rs:
        continue
    allr = np.concatenate(rs)
    f = np.bincount(allr, minlength=N).astype(float)
    n = len(allr); pairs = n * (n - 1) / 2
    co = (f * (f - 1) / 2).sum()
    z = (co - pairs / N) / np.sqrt(pairs * 28 / 841) if pairs > 0 else 0
    if pairs > 500:
        print(f"  length {ln:3d}: {len(rs):3d} lines {n:5d} runes  coincidences {int(co):7d}  expected {pairs / N:9.1f}  z = {z:+5.2f}  IoC {co / pairs * N:.3f}   top runes {' '.join(lp.LAT[i] + ':' + str(int(f[i])) for i in np.argsort(-f)[:4])}")
