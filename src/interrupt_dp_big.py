"""Interrupter-tolerant decode (interrupt_dp.py: any rune may be a filler, any key element may be
skipped) over the LARGE enumeration of the decode sweeps: one- and two-level sequences, their
pairwise sums / differences / products, three-level compositions, core triples and shifted pairs
(about 84,000 sequences).  Until now these were only tested with aligned methods (table tests,
prefix decodes with at most two slips), which 10 % filler runes would defeat.
Windows: first 120 runes after each of the 13 titled starts, runes and differences; key offsets 0-300;
all 29 constants; both signs.
Usage: interrupt_dp_big.py part parts"""
import sys, os, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_argv = sys.argv; sys.argv = ["x"]
import expr_decode2 as D2
import interrupt_dp as q
sys.argv = _argv
sys.stdout.reconfigure(encoding="utf-8")
import lp
from solved import S
N = 29; NR = 120; MK = 301 + NR + 40
D2.need = MK
STARTS = [(7, 0), (8, 0), (8, 119), (8, 812), (9, 0), (11, 0), (12, 0), (13, 0), (13, 1433), (14, 0), (14, 1468), (15, 0), (15, 3008)]

if __name__ == "__main__":
    part, parts = int(sys.argv[1]), int(sys.argv[2]); t0 = time.time()
    wins = []
    for k, a in STARTS:
        c = np.array(lp.idx(S[k])[a:a + NR + 1], dtype=np.int64)
        wins.append((f"sec {k} from {a} runes", c[:NR])); wins.append((f"sec {k} from {a} differences", (c[1:] - c[:-1]) % N))
    best = {w: (-1e9, "") for w, _ in wins}; count = 0; last = time.time(); seen = set()
    for name, raw, kind in D2.streams(part, parts):
        K = np.asarray(raw % N).astype(np.int64)[:MK]
        if len(K) < MK or np.bincount(K, minlength=N).max() > 0.15 * MK:
            continue
        h = K.tobytes()
        if h in seen:
            continue
        seen.add(h); count += 1
        for w, sym in wins:
            sc = q.dp(sym, K)
            lim = -355 if len(sym) >= NR else -355 * len(sym) / NR
            if sc[0] > best[w][0]:
                best[w] = (sc[0], f"{name} end {sc[1]} t={sc[2]} c{sc[3]:+d} s{sc[4]:+d}")
            if sc[0] > lim:
                s2, txt, m = q.trace(sym, K, sc[1], sc[2], sc[3], sc[4])
                print(f"   candidate {w}: {sc[0]:.1f} {name} end {sc[1]} t={sc[2]} c{sc[3]:+d} s{sc[4]:+d}: {txt}", flush=True)
        if time.time() - last > 600:
            last = time.time(); print(f"  {count} streams, best so far {max(b[0] for w, b in best.items() if 'from 1433' not in w):.1f}  [{time.time() - t0:.0f}s]", flush=True)
    print(f"\n{count} streams. Best per window (control with fillers and skips -313, clean English -299, noise about -385 for 120 runes):")
    for w, _ in wins:
        print(f"  {w:34s}: {best[w][0]:7.1f}  {best[w][1]}")
    print(f"[{time.time() - t0:.0f}s]")
