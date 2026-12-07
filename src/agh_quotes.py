"""Task 4: hot segments against the quotation-mark passages and the numbered list of section 14.
Quote spans (section-relative rune numbers, from the vault notes on the page images): section 8 930-948,
section 11 1847-1866, section 15 75-87, 171-229, 571-639, 2882-2952.  Converted to text word numbers;
overlap with the hot segments from agh_segment.txt and the posterior from agh_boundaries."""
import sys, os; sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from agh_common import *

QUOTES = [(8, 930, 948), (11, 1847, 1866), (15, 75, 87), (15, 171, 229), (15, 571, 639), (15, 2882, 2952)]
HOT = [(1940, 1955), (1692, 1720), (1164, 1177), (2784, 2799), (850, 858), (1742, 1772), (96, 110), (784, 789), (2354, 2368), (2221, 2234), (1566, 1575)]
sec_start = {s: int(np.flatnonzero(sec == s)[0]) for s in range(7, 16)}
hotw = np.zeros(nw, bool)
for a, b in HOT: hotw[a:b + 1] = True
print(f"words inside hot segments: {hotw.sum()} of {nw} ({100 * hotw.mean():.1f} %)")
for s, r0, r1 in QUOTES:
    g0 = sec_start[s] + r0; g1 = sec_start[s] + r1
    w0 = int(wi[g0]); w1 = int(wi[min(g1, len(c) - 1)])
    ins = hotw[w0:w1 + 1].sum()
    near = [(a, b) for a, b in HOT if b >= w0 - 10 and a <= w1 + 10]
    print(f"quote section {s} runes {r0}-{r1}: text words {w0}..{w1} ({w1 - w0 + 1} words); words in hot segments {ins}; hot segments within 10 words: {near}")
    print("   " + "  ".join(("" if beta[k] == 0 else "~") + wstr(WORDS[k]) for k in range(w0, w1 + 1)))
# numbered list of section 14: find the digit marks in the transcription
from solved import S
t = S[14]; pos = 0; marks = []
for i, ch in enumerate(t):
    if ch in lp.RUNE_IDX: pos += 1
    elif ch.isdigit() and (i + 1 < len(t) and t[i + 1] == "-"): marks.append((ch, pos))
for d, p in marks:
    k = int(wi[sec_start[14] + p])
    print(f"list item {d} of section 14 starts at text word {k}")
