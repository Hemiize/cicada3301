import sys, collections
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np, lp, cumsum_key as CK
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L)
CW = [tuple(c[first[k]:first[k] + L[k]]) for k in range(nw)]
rng = np.random.default_rng(2)
def pairs(ws):
    n = collections.Counter(ws); return sum(v * (v - 1) // 2 for v in n.values())
def null_words(Lw, reps=400):
    # random words of that length with the real doubles rate (19 % of chance)
    out = []
    for _ in range(reps):
        ws = []
        for _ in range(Lw[1]):
            x = [int(rng.integers(29))]
            while len(x) < Lw[0]:
                v = int(rng.integers(29))
                if v == x[-1] and rng.random() > 0.19: continue
                x.append(v)
            ws.append(tuple(x))
        out.append(pairs(ws))
    return np.mean(out), np.std(out)
for Lw in range(1, 7):
    ws = [x for x in CW if len(x) == Lw]; m, s = null_words((Lw, len(ws)))
    top = collections.Counter(ws).most_common(4)
    print(f"words of {Lw} runes: {len(ws)}; equal pairs of words {pairs(ws)}; random words {m:.1f} ± {s:.1f}; z {(pairs(ws) - m) / max(s, 1e-9):+.1f}; most frequent: " + ", ".join(f"{'-'.join(lp.LAT[v] for v in k)} {n}" for k, n in top))
# first five runes of longer words against 5-rune words? same start (5 runes) between any two words of 5+
st = [x[:5] for x in CW if len(x) >= 5]; print("words of 5+ runes with the same first five runes:", pairs(st), f"(chance {len(st) * (len(st) - 1) / 2 / 29 ** 5:.3f})")
st = [x[:4] for x in CW if len(x) >= 4]; print("words of 4+ runes with the same first four runes:", pairs(st), f"(chance {len(st) * (len(st) - 1) / 2 / (29 * 28 ** 3):.2f})")
st = [x[:3] for x in CW if len(x) >= 3]; print("words of 3+ runes with the same first three runes:", pairs(st), f"(chance {len(st) * (len(st) - 1) / 2 / (29 * 28 ** 2):.1f})")
