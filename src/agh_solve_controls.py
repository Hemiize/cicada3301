"""Task 2 validation: planted English (every word kept with probability 1/2, i.e. non-contiguous like the
even-sum words) under five random place alphabets; how often does the solver recover it, what is the score
of the truth against the best found, and does the 'constraint cost' (best unconstrained score minus best
consistent score) separate true English from the same cipher with its runes shuffled inside each place class
(keeps the number of coincidences, places them at random)?"""
import sys, os; sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, time
from agh_common import *
from agh_lm import unigram
from agh_solver import Dict, solve, consistent, order_words

rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 5)
SIZES = [int(s) for s in sys.argv[2].split(",")] if len(sys.argv) > 2 else [6, 10, 15]
REPS = int(sys.argv[3]) if len(sys.argv) > 3 else 12
BEAM = int(sys.argv[4]) if len(sys.argv) > 4 else 1000
NSH = 6
lp_ = unigram(); D = Dict(lp_)
eng = english_words(); SRC = [x for x in (pspell(wd) for wd in eng["emerson"] + eng["mabinogion"]) if x and len(x) <= 14]


def place_shuffle(cw):
    out = [list(x) for x in cw]
    for t in range(P):
        slots = [(i, q) for i, x in enumerate(cw) for q in range(t, len(x), P)]
        vals = [cw[i][q] for i, q in slots]; rng.shuffle(vals)
        for (i, q), v in zip(slots, vals): out[i][q] = v
    return [tuple(x) for x in out]


def uncon(cw):
    s = 0.0
    for x in cw:
        r = solve([x], D, beam=5, M=5, nbest=1)
        s += r[0][0] if r else -50
    return s


def cost(cw, beam=BEAM):
    r = solve(cw, D, beam=beam)
    if not r: return None, None
    return uncon(cw) - r[0][0], r


if __name__ == "__main__":
    for n in SIZES:
        acc = []; accl = []; fails = []; gap = []; truthbest = []; zc = []; costs = []; nullc = []; t0 = time.time()
        for rep in range(REPS):
            st = int(rng.integers(0, len(SRC) - 4 * n)); pw = [x for x in SRC[st:st + 4 * n] if rng.random() < 0.5][:n]
            perms = [rng.permutation(N) for _ in range(P)]
            cw = [tuple(int(perms[q % P][v]) for q, v in enumerate(x)) for x in pw]
            cst, r = cost(cw)
            if r is None: continue
            best = r[0][1]; _, linked = order_words(cw)
            ok = [a == b for a, b in zip(best, pw)]
            acc.append(np.mean(ok)); accl.append(np.mean([o for o, l in zip(ok, linked) if l]) if any(linked) else np.nan)
            ts = sum(lp_.get(x, -40.0) for x in pw)
            gap.append(r[0][0] - ts); truthbest.append(best == pw)
            nsa = [c for c, _ in (cost(place_shuffle(cw)) for _ in range(NSH))]; ns = [c for c in nsa if c is not None]
            fails.append(1 - len(ns) / NSH); costs.append(cst)
            if len(ns) >= 2: nullc.append(np.mean(ns)); zc.append((np.mean(ns) - cst) / max(np.std(ns), 1e-6))
            if rep < 3:
                print(f"   example n={n}: truth  {' '.join(''.join(lp.LAT[v] for v in x) for x in pw)}")
                print(f"                best   {' '.join(''.join(lp.LAT[v] for v in x) for x in best)}   (score {r[0][0]:.1f}, truth {ts:.1f})")
        print(f"n = {n} words ({len(acc)} plants, {time.time() - t0:.0f} s): words right {np.mean(acc) * 100:.0f} %, among linked words {np.nanmean(accl) * 100:.0f} %; "
              f"truth = best in {np.mean(truthbest) * 100:.0f} %; best minus truth score {np.mean(gap):.1f} ± {np.std(gap):.1f}; "
              f"constraint cost true {np.mean(costs):.1f}, place-shuffled {np.mean(nullc):.1f}, z (shuffled minus true) {np.mean(zc):+.2f} ± {np.std(zc):.2f}; shuffled versions with no consistent reading {100 * np.mean(fails):.0f} %")
        sys.stdout.flush()
