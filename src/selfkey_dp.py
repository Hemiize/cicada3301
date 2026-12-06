"""The book's own runes as key, with the decoders that tolerate nulls and skipped key
elements.  The earlier self-key test (selfkey_tests.py) needed exact alignment.  A cipher
text is flat, so unlike an English text it is a possible key for the flat unsolved pages.
Key streams: all runes of the book in order (sections 0-17), reversed, their differences,
running sums, Gematria primes and primes - 1 of the runes (mod 29; mod 28 for shape W).
Every key offset; first 121 runes of every unsolved section.
Decoders: interrupt_dp (runes and differences, nulls + key skips) and null_chain_dp
(steps between real runes, shapes A, M, W)."""
import sys, os, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
_argv = sys.argv; sys.argv = ["x"]
import interrupt_dp as q
import null_chain_dp as nc
sys.argv = _argv
sys.stdout.reconfigure(encoding="utf-8")
import lp
from solved import S
N = 29; NR = 120
PR = np.array(lp.PRIME, dtype=np.int64)

if __name__ == "__main__":
    t0 = time.time()
    allr = np.concatenate([np.array(lp.idx(S[k]), dtype=np.int64) for k in range(len(S))])
    uns = np.concatenate([np.array(lp.idx(S[k]), dtype=np.int64) for k in range(7, 16)])
    raw = {"book runes": allr, "book runes reversed": allr[::-1], "unsolved runes": uns,
           "book differences": (allr[1:] - allr[:-1]) % N, "book running sum": np.cumsum(allr),
           "book primes": PR[allr], "book primes - 1": PR[allr] - 1, "book running prime sum": np.cumsum(PR[allr]),
           "book index + 1": allr + 1}
    print(f"book: {len(allr)} runes; {len(raw)} key streams  [{time.time() - t0:.0f}s]"); sys.stdout.flush()
    wins = [(k, np.array(lp.idx(S[k])[:NR + 1], dtype=np.int64)) for k in (7, 8, 9, 11, 12, 13, 14, 15)]
    rng = np.random.default_rng(2)
    rk = rng.integers(0, N, len(allr))
    c = wins[0][1]
    print("noise (random key of the same length): interrupt runes %.1f, differences %.1f, chain A/M %.1f, chain W %.1f" % (
        q.dp(c[:NR], rk)[0], q.dp((c[1:] - c[:-1]) % N, rk)[0], nc.dp(c, rk)[0], nc.dp(c, rk % 28, variants=nc.WVARIANTS)[0])); sys.stdout.flush()
    for nm, r in raw.items():
        K29 = (r % N).astype(np.int64); K28 = (r % 28).astype(np.int64)
        for k, c in wins:
            res = []
            sc = q.dp(c[:NR], K29)
            res.append((sc[0], "interrupt runes", lambda sc=sc: q.trace(c[:NR], K29, sc[1], sc[2], sc[3], sc[4])[1]))
            d = (c[1:] - c[:-1]) % N
            sc2 = q.dp(d, K29)
            res.append((sc2[0], "interrupt differences", lambda sc2=sc2: q.trace(d, K29, sc2[1], sc2[2], sc2[3], sc2[4])[1]))
            sc3 = nc.dp(c, K29)
            res.append((sc3[0], f"chain {nc.VARIANTS[sc3[3]]}", lambda sc3=sc3: nc.trace(c, K29, sc3)[1]))
            sc4 = nc.dp(c, K28, variants=nc.WVARIANTS)
            res.append((sc4[0], f"chain {nc.WVARIANTS[sc4[3]]}", lambda sc4=sc4: nc.trace(c, K28, sc4, variants=nc.WVARIANTS)[1]))
            line = f"  {nm}, sec {k}: " + ", ".join(f"{name} {s:.1f}" for s, name, _ in res)
            print(line + f"  [{time.time() - t0:.0f}s]"); sys.stdout.flush()
            for s, name, tr in res:
                if s > -375:
                    print(f"     candidate {name} {s:.1f}: {tr()}"); sys.stdout.flush()
