"""Task 3: relations between place alphabets that need no plaintext.
A. Step permutation: sigma_{t+1} = pi o sigma_t with one pi for all places and all hot segments.
   Statistic: best assignment value of A = sum_{segment, t} n_{s,t} (x) n_{s,t+1} (rune counts at class t and t+1).
B. Pairs of segments: sigma^{(2)}_t = rho o sigma^{(1)}_t with one rho for all five places.
   Statistic: best assignment value of B = sum_t n_{1,t} (x) n_{2,t}.
Null: every (segment, class) relabelled by its own random permutation (keeps each segment's inner pattern;
hot_cross2-style).  Planted: English segments of the same sizes under alphabets that obey the relation."""
import sys, os; sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import linear_sum_assignment
from agh_common import *

rng = np.random.default_rng(303)
SEGS = [(969, 980), (843, 858), (584, 592), (1392, 1400), (431, 440), (867, 881), (40, 48), (396, 401), (1176, 1184), (1116, 1125)]
eng = english_words(); SRC = [x for x in (pspell(wd) for wd in eng["emerson"] + eng["mabinogion"]) if x]


def counts(words):
    H = np.zeros((P, N))
    for x in words:
        for q, v in enumerate(x): H[q % P, v] += 1
    return H


def relabel(H):
    return np.array([H[t][rng.permutation(N)] for t in range(P)])


def assign(M):
    r, cidx = linear_sum_assignment(M, maximize=True); return M[r, cidx].sum()


def statA(Hs, cyc=False):
    A = np.zeros((N, N))
    for H in Hs:
        for t in range(P - 1 + cyc): A += np.outer(H[t], H[(t + 1) % P])
    return assign(A)


def statB(H1, H2):
    return assign(sum(np.outer(H1[t], H2[t]) for t in range(P)))


def eng_segments(sizes, relation):
    out = []
    pi = rng.permutation(N); rho = rng.permutation(N)
    for k, n in enumerate(sizes):
        st = int(rng.integers(0, len(SRC) - 4 * n)); pw = [x for x in SRC[st:st + 4 * n] if rng.random() < 0.5][:n]
        if relation == "step":
            s0 = rng.permutation(N); sig = [s0]
            for t in range(1, P): sig.append(pi[sig[-1]])
        elif relation == "pair":
            if k % 2 == 0: base = [rng.permutation(N) for _ in range(P)]; sig = base
            else: sig = [rho[b] for b in base]
        else:
            sig = [rng.permutation(N) for _ in range(P)]
        out.append([tuple(int(sig[q % P][v]) for q, v in enumerate(x)) for x in pw])
    return out


def run_A(segs, label, NR=2000):
    Hs = [counts(s) for s in segs]
    real = statA(Hs); nul = np.array([statA([relabel(H) for H in Hs]) for _ in range(NR)])
    print(f"A {label}: {real:.0f} against {nul.mean():.1f} ± {nul.std():.1f}, z {(real - nul.mean()) / nul.std():+.2f}, P {(np.sum(nul >= real) + 1) / (NR + 1):.4f}")
    return (real - nul.mean()) / nul.std()


def run_B(segs, label, NR=1000, show=True):
    Hs = [counts(s) for s in segs]; ps = []; zs = []
    for i in range(len(Hs)):
        for j in range(i + 1, len(Hs)):
            real = statB(Hs[i], Hs[j]); nul = np.array([statB(Hs[i], relabel(Hs[j])) for _ in range(NR)])
            ps.append((np.sum(nul >= real) + 1) / (NR + 1)); zs.append((real - nul.mean()) / nul.std())
    ps = np.array(ps); zs = np.array(zs)
    print(f"B {label}: {len(ps)} pairs; P < 0.05: {(ps < 0.05).sum()} (expected {0.05 * len(ps):.1f}); P < 0.01: {(ps < 0.01).sum()} (expected {0.01 * len(ps):.2f}); mean z {zs.mean():+.2f}; largest z {zs.max():+.2f}")
    return ps, zs


sizes = [b - a for a, b in SEGS]
real = [EW[a:b] for a, b in SEGS]
print("hot segments used (even-sum word index ranges):", SEGS, "sizes", sizes)
run_A(real, "real hot segments")
for rel in ("step", "none"):
    zz = [run_A(eng_segments(sizes, rel), f"planted English, relation '{rel}'", NR=500) for _ in range(5)]
    print(f"   -> planted '{rel}': z {np.mean(zz):+.2f} ± {np.std(zz):.2f}")
print()
ps, zs = run_B(real, "real hot segments, all pairs")
for rel in ("pair", "none"):
    for _ in range(2):
        segs = eng_segments(sizes, rel)
        if rel == "pair":
            # only the pairs (0,1), (2,3), ... share rho with each other within a pair? no: base changes per pair; check matched pairs
            Hs = [counts(s) for s in segs]; zz = []
            for i in range(0, len(Hs) - 1, 2):
                r = statB(Hs[i], Hs[i + 1]); nul = np.array([statB(Hs[i], relabel(Hs[i + 1])) for _ in range(500)])
                zz.append((r - nul.mean()) / nul.std())
            print(f"B planted related pairs (same alphabets up to one relabelling): z per pair {np.round(zz, 2)}")
        else:
            run_B(segs, "planted English, unrelated alphabets", NR=300)
