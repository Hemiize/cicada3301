"""Does the echo distance change along the text?  If a word were keyed by the digits of a growing
number, the echo would sit at the digit count: distance 3, then 4, then 5.  In-word equal runes at
distances 2-7 in eight equal bins of the word number (running through sections 7-15, and inside
each section)."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from solved import S
from words2 import word_spans2
N = 29
rows = []     # (global word number, word number in section, relative position in section, cipher)
g = 0
for k in (7, 8, 9, 11, 12, 13, 14, 15):
    c = np.array(lp.idx(S[k])); sp = word_spans2(S[k])
    for w, (a, b) in enumerate(sp):
        rows.append((g, w, w / len(sp), c[a:b])); g += 1
for label, key, edges in (("word number through the text", 0, np.linspace(0, g, 9)), ("word number inside the section", 1, [0, 30, 60, 100, 150, 220, 320, 480, 2000]),
                          ("relative position inside the section", 2, np.linspace(0, 1.0001, 9))):
    print(label + " (z of the rate against 1/29; hits/slots for distance 5)")
    for bi in range(8):
        sel = [r[3] for r in rows if edges[bi] <= r[key] < edges[bi + 1]]
        out = []
        for d in range(2, 8):
            h = sum(int((w[:-d] == w[d:]).sum()) for w in sel if len(w) > d); n = sum(len(w) - d for w in sel if len(w) > d)
            out.append(((h - n / N) / np.sqrt(n / N * (1 - 1 / N)), h, n))
        print(f"   bin {bi} ({len(sel):4d} words): " + "  ".join(f"d{d}: {z:+.1f}" for d, (z, h, n) in zip(range(2, 8), out)) + f"   d5: {out[3][1]}/{out[3][2]}")
