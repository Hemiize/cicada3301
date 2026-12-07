"""Is index-sum parity the sharpest word flag?  For many word functionals F with classes, measure
(a) the echo (rune i == rune i+5 inside a word) per class, chi-square across classes,
(b) the first-rune hole (equal-length words of the same class within five words beginning alike) per class."""
import sys
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.argv = ["x"]
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
Ly = CK.layout(); c = Ly["c"].astype(int); n = len(c); w = Ly["w"]; sec = Ly["sec"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L)
pos = np.arange(n) - first[wi]; f0 = c[first]; wsec = sec[first]
P = np.array(lp.PRIME)[c] if hasattr(lp, "PRIME") else None
red = lambda v: np.add.reduceat(v, first)
ws = red(c)
F = {}
for m in (2, 3, 4, 5, 6, 7, 8, 29): F[f"index sum mod {m}"] = ws % m
for k in range(5): F[f"XOR of bit {k} of the indices"] = red((c >> k) & 1) % 2
if P is not None:
    for m in (3, 4, 5, 8): F[f"prime sum mod {m}"] = red(P) % m
F["alternating sum mod 2 (same as sum)"] = red(c * (1 - 2 * (pos % 2))) % 2
F["sum of index*place mod 2"] = red(c * (pos + 1)) % 2
F["sum of index*place mod 3"] = red(c * (pos + 1)) % 3
F["sum mod 29, parity of that"] = (ws % 29) % 2
F["sum of (index+1) mod 2 (sum + length)"] = (ws + L) % 2
F["sum of (index+1) mod 4"] = (ws + L) % 4
F["sum without the first rune mod 2"] = (ws - f0) % 2
F["sum without the last rune mod 2"] = (ws - c[first + L - 1]) % 2
F["first rune parity"] = f0 % 2
F["last rune parity"] = c[first + L - 1] % 2
F["count of odd runes mod 4"] = red(c % 2) % 4
F["sum of the first five runes mod 2"] = red(np.where(pos < 5, c, 0)) % 2
F["sum of the runes from the sixth on mod 2"] = red(np.where(pos >= 5, c, 0)) % 2
F["length parity"] = L % 2
F["word number parity"] = np.arange(nw) % 2
# echo events
i = np.where((pos + 5 < L[wi]))[0]; echo = c[i] == c[i + 5]; ew = wi[i]
print(f"echo pairs {len(i)}, echoes {echo.sum()} ({100 * echo.mean():.2f} %)")
rows = []
for name, v in F.items():
    cls = v[ew]; chi = 0; parts = []
    for k in np.unique(v):
        m = cls == k; e = m.sum() * echo.mean()
        if e > 0: chi += (echo[m].sum() - e) ** 2 / (e * (1 - echo.mean()))
        parts.append(f"{k}: {echo[m].sum()}/{m.sum()}")
    df = len(np.unique(v)) - 1; rows.append(((chi - df) / np.sqrt(2 * df), name, " ".join(parts) if df < 8 else ""))
rows.sort(key=lambda r: -r[0])
print("\n(a) echo by class, sharpest first")
for r in rows[:12]: print(f"   z {r[0]:+5.1f}  {r[1]}   {r[2]}")
# first-rune hole
A = []; B = []
for d in range(1, 6):
    a = np.arange(nw - d); b = a + d; ok = (wsec[a] == wsec[b]) & (L[a] == L[b]); A.append(a[ok]); B.append(b[ok])
A = np.concatenate(A); B = np.concatenate(B); eq = f0[A] == f0[B]
print(f"\n(b) equal-length pairs within five words: {len(A)}, beginning alike {eq.sum()} (chance {len(A) / 29:.1f})")
rows = []
for name, v in F.items():
    best = None
    for k in np.unique(v):
        m = (v[A] == k) & (v[B] == k)
        if m.sum() < 150: continue
        e = m.sum() / 29; z = (eq[m].sum() - e) / np.sqrt(e * 28 / 29)
        if best is None or z < best[0]: best = (z, k, int(eq[m].sum()), int(m.sum()))
    if best: rows.append((best[0], name, best))
rows.sort(key=lambda r: r[0])
for r in rows[:12]: print(f"   z {r[0]:+5.1f}  {r[1]}: class {r[2][1]}: {r[2][2]} of {r[2][3]} pairs")
