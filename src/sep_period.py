"""Periodic key that also advances on the separators (word breaks, full stops, line ends).
Coincidence count at lag L in the index laws W, V, X of sep_law_sweep.py, L = 1..1500,
each section and all sections; z against 1/29.  A repeating key of period L gives the English
rate (about 1.7 / 29) at L, 2L ...: z of roughly +10 in a section of 1,000 runes."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from solved import S
N = 29


def laws_of(t):
    c = []; W = []; V = []; X = []; r = wb = st = lb = 0; seen = False
    for ch in t:
        if ch in lp.RUNE_IDX:
            c.append(lp.RUNE_IDX[ch]); W.append(r + wb + st); V.append(r + wb + 2 * st); X.append(r + wb + st + lb); r += 1; seen = True
        elif seen and ch == "-": wb += 1
        elif seen and ch == ".": st += 1
        elif seen and ch == "/": lb += 1
    return np.array(c), {"W": np.array(W), "V": np.array(V), "X": np.array(X)}


rng = np.random.default_rng(2)
def scan(c, idx, LMAX=1500):
    A = np.full(idx.max() + 1, -1); A[idx] = c
    out = np.zeros(LMAX + 1)
    for L in range(1, LMAX + 1):
        a, b = A[:-L], A[L:]; ok = (a >= 0) & (b >= 0); n = ok.sum()
        if n < 50:
            continue
        h = (a[ok] == b[ok]).sum(); out[L] = (h - n / N) / np.sqrt(n / N * (1 - 1 / N))
    return out
tot = {}
for k in (7, 8, 9, 11, 12, 13, 14, 15):
    c, laws = laws_of(S[k])
    for law, idx in laws.items():
        z = scan(c, idx, min(1500, len(c) // 2)); z[1] = 0
        tot.setdefault(law, []).append(z)
        L = int(z.argmax())
        print(f"section {k:2d} law {law}: largest z {z.max():5.2f} at lag {L}; second {np.sort(z)[-2]:.2f}")
    if k == 12:      # control: English, Vigenere key of period 37 in law W, 10 % fillers
        from fingerprint import prose_corpus
        eng = np.array(prose_corpus("runes", "train")[:len(c)]); key = rng.integers(0, N, 37)
        ctl = np.where(rng.random(len(c)) < 0.10, rng.integers(0, N, len(c)), (eng + key[laws["W"] % 37]) % N)
        z = scan(ctl, laws["W"], 500); print(f"   control (period 37 in law W, 10 % fillers): z {z.max():.1f} at lag {int(z.argmax())}; law R would show {scan(ctl, np.arange(len(c)), 500).max():.1f}")
for law, zs in tot.items():
    m = min(len(z) for z in zs); s = sum(z[:m] for z in zs) / np.sqrt(len(zs))
    print(f"all sections, law {law}, lags 1-{m - 1}: largest combined z {s.max():.2f} at lag {int(s.argmax())}")
