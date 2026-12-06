"""Interrupter-tolerant decode (see interrupt_dp.py) over the one- and two-level enumerated
sequences, key offset 0..300, first 120 runes of every section, runes and differences.
Usage: interrupt_dp_expr.py part parts"""
import sys, os, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
_argv = sys.argv; sys.argv = ["x"]
import expr_sweep as e
import interrupt_dp as q
sys.argv = _argv
sys.stdout.reconfigure(encoding="utf-8")
import lp
from solved import S
N = 29; NR = 120; M = 301 + NR + 40

if __name__ == "__main__":
    part = int(sys.argv[1]); parts = int(sys.argv[2])
    t0 = time.time()
    l1 = e.gen_level1(); l2 = e.gen_level2(l1)
    streams = dict(l1); streams.update(l2)
    wins = []
    for k in (7, 8, 9, 11, 12, 13, 14, 15):
        c = np.array(lp.idx(S[k])[:NR + 1], dtype=np.int64)
        wins.append((f"sec {k} runes", c[:NR])); wins.append((f"sec {k} differences", (c[1:] - c[:-1]) % N))
    best = {w: (-1e9, "") for w, _ in wins}
    count = 0; last = time.time()
    for j, (nm, v) in enumerate(streams.items()):
        if j % parts != part:
            continue
        K = np.asarray(v[:M] % N).astype(np.int64)
        if np.bincount(K, minlength=N).max() > 0.15 * M:
            continue
        count += 1
        for w, sym in wins:
            sc = q.dp(sym, K)
            if sc[0] > best[w][0]:
                best[w] = (sc[0], f"{nm} end {sc[1]} t={sc[2]} c{sc[3]:+d} s{sc[4]:+d}")
                if sc[0] > -355:
                    s2, txt, m = q.trace(sym, K, sc[1], sc[2], sc[3], sc[4])
                    print(f"   candidate {w}: {sc[0]:.1f} {nm} end {sc[1]} t={sc[2]} c{sc[3]:+d} s{sc[4]:+d}: {txt}"); sys.stdout.flush()
        if time.time() - last > 300:
            last = time.time()
            print(f"  {count} streams, best so far {max(best.values())[0]:.1f}  [{time.time() - t0:.0f}s]"); sys.stdout.flush()
    print(f"\n{count} streams. Best per window (control with interrupters -313, clean English -299, noise about -390 here):")
    for w, _ in wins:
        print(f"  {w:22s}: {best[w][0]:7.1f}  {best[w][1]}")
