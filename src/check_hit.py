import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
import section_sweep as SS
from words2 import text_words, rune_spell
N = 29
TW = text_words(os.path.join(os.path.dirname(__file__), "..", "data", "texts", "emerson_essays1.txt"))
ws = [np.array(rune_spell(w)) for w in TW]; ws = [w for w in ws if len(w)]
last = np.array([int(w[-1]) for w in ws])
sec, off = int(sys.argv[1]), int(sys.argv[2])
c, idx, place = SS.DATA[sec]
key = last[off + idx["D"]]
for name, p in (("c + key", (c + key) % N), ("c - key", (c - key) % N)):
    h = np.bincount(p, minlength=N); n = len(p)
    chi = ((h - n / N) ** 2 / (n / N)).sum(); ioc = (h * (h - 1)).sum() / (n * (n - 1)) * N
    print(f"{name}: chi-square {chi:.1f} on 28, IoC x 29 = {ioc:.3f}")
    print("   counts:", " ".join(f"{lp.LAT[i]}{h[i]}" for i in np.argsort(-h)))
    out = []; w0 = -1
    for r, w in zip(p[:260], idx["D"][:260]):
        if w != w0 and w0 >= 0: out.append(" ")
        out.append(lp.LAT[r]); w0 = w
    print("   " + "".join(out))
print("key words used (first 40):", " ".join(TW[off:off + 40]) if len(TW) == len(ws) else "(word list differs)")
print("key value counts:", np.bincount(key, minlength=N))
