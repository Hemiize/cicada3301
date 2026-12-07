"""Task 2 on the real hot segments: best readings (even-sum words only) under five place alphabets, and the
constraint cost (best unconstrained minus best consistent score) against the same segment with its runes
shuffled inside each place class.  Compare with agh_solve_controls.txt for planted English of the same size."""
import sys, os; sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import agh_solve_controls as SC
from agh_common import *
from agh_solver import order_words

SEGS = [(969, 980), (843, 858), (584, 592), (1392, 1400), (431, 440), (867, 881), (40, 48), (396, 401), (1176, 1184), (1116, 1125)]
BEAM = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
NS = 10
for a, b in SEGS:
    cw = EW[a:b]; _, linked = order_words(cw)
    cst, r = SC.cost(cw)
    nsa = [c for c, _ in (SC.cost(SC.place_shuffle(cw)) for _ in range(NS))]; ns = [c for c in nsa if c is not None]
    print(f"\ntext words {ev[a]}..{ev[b - 1]} (section {wsec[ev[a]]}), {b - a} even-sum words; cipher: {'  '.join(wstr(x) for x in cw)}")
    if r is None: print("   no consistent reading"); continue
    if not ns: ns = [np.nan]
    print(f"   constraint cost {cst:.1f}; place-shuffled {np.mean(ns):.1f} ± {np.std(ns):.1f}; z (shuffled minus real) {(np.mean(ns) - cst) / max(np.std(ns), 1e-6) if len(ns) > 1 else float('nan'):+.2f}; shuffles with no consistent reading {NS - len(ns)} of {NS}")
    for sc, words in r[:5]:
        print(f"   {sc:7.1f}  " + " ".join(("" if l else "(") + "".join(lp.LAT[v] for v in x) + ("" if l else ")") for x, l in zip(words, linked)))
    sys.stdout.flush()
print("\n(words in brackets share no rune with any other word of the segment at the same place class: their reading is unconstrained)")
