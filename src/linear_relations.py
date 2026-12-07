"""Every short linear relation among neighbouring runes: how often does a0*c[i] + a1*c[i+1] + ... = b (mod 29) hold?
Chance 1/29.  The doubles deficit is the relation (1,-1) = 0.  Windows of 2..5 runes, coefficients -3..3 (window 5: -2..2),
every constant b.  Also in the read sections' ciphertext as a comparison."""
import sys, itertools
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.argv = ["x"]
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
Ly = CK.layout(); c = Ly["c"].astype(int); n = len(c)
rng = np.random.default_rng(0)
def scan(c, tag, show=12):
    n = len(c); rows = []
    for W, rngc in ((2, range(-14, 15)), (3, range(-4, 5)), (4, range(-3, 4)), (5, range(-2, 3))):
        for a in itertools.product(rngc, repeat=W):
            if a[0] <= 0 or a[-1] == 0 or (W == 2 and a[0] == -a[1] and a[0] > 1): continue
            v = np.zeros(n - W + 1, int)
            for j, aj in enumerate(a): v += aj * c[j:n - W + 1 + j]
            h = np.bincount(v % 29, minlength=29); e = len(v) / 29; sd = np.sqrt(e * 28 / 29)
            for b in (int(h.argmin()), int(h.argmax())):
                rows.append(((h[b] - e) / sd, a, b, int(h[b]), e))
    z = np.array([r[0] for r in rows])
    print(f"{tag}: {len(rows) // 2} relations x 29 constants; emptiest cells:")
    rows.sort(key=lambda r: r[0])
    for r in rows[:show]: print(f"    z {r[0]:+6.1f}  coefficients {r[1]}, constant {r[2]}: {r[3]} (expected {r[4]:.0f})")
    print("  fullest cells:")
    for r in rows[::-1][:5]: print(f"    z {r[0]:+6.1f}  coefficients {r[1]}, constant {r[2]}: {r[3]} (expected {r[4]:.0f})")
    return rows
scan(c, "sections 7-15")
x = rng.integers(0, 29, n)
for i in range(1, n):
    while x[i] == x[i - 1] and rng.random() > 0.19: x[i] = rng.integers(29)
scan(x, "random runes with the doubles removed to 19 %", show=4)
