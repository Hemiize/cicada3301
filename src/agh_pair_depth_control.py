"""Control for agh_pair_depth through the same selection: 13 stretches of 12 even-sum slots replaced by English
words of the slot lengths (in passage order) under one key per exact place; the exact-place segmentation picks
its MAP segments (G >= 5) as on the real text; profile of agreeing places 0-4 for pairs inside the picked
segments.  Variant HALF: only every other slot in a stretch gets English under the key (the rest stays real
cipher), to mimic segments of which only part is hot."""
import sys, os; sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agh_segment_exact import gain_exact
from agh_segcore import *

eng = english_words(); SRC = [x for x in (pspell(wd) for wd in eng["emerson"] + eng["mabinogion"]) if x]


def prof(groups):
    h = np.zeros(6)
    for S in groups:
        for i in range(len(S)):
            for j in range(i + 1, len(S)):
                x, y = S[i], S[j]; m = min(len(x), len(y), 5)
                h[sum(x[q] == y[q] for q in range(m))] += 1
    return h


for variant in ("FULL", "HALF"):
    rows = []
    for rep in range(5):
        words = list(EW)
        for s0 in rng.choice(np.arange(0, ne - 12, 24), 13, replace=False):
            st = int(rng.integers(0, len(SRC) - 800)); pool = SRC[st:st + 800]; alph = [rng.permutation(N) for _ in range(16)]
            for s in range(s0, s0 + 12):
                c_ = [x for x in pool if len(x) == len(EW[s])]
                if not c_: continue
                pool = pool[pool.index(c_[0]) + 1:]
                if variant == "HALF" and (s - s0) % 2: continue
                words[s] = tuple(int(alph[q][v]) for q, v in enumerate(c_[0]))
        G = seg_gains(gain_exact(words)); segs = [s for s in best_segments(G, 4.0) if s[2] >= 5]
        h = prof([words[a:b] for a, b, _ in segs]); rows.append(h)
        print(f"{variant} rep {rep}: {len(segs)} segments picked, {sum(b - a for a, b, _ in segs)} words; pairs with 0/1/2/3+ agreeing places: {h[0]:.0f} / {h[1]:.0f} / {h[2]:.0f} / {h[3:].sum():.0f};  3+ per 1-agreement {h[3:].sum() / max(h[1], 1):.3f}")
        sys.stdout.flush()
    r = np.array(rows); print(f"{variant}: mean 3+ per 1-agreement {np.mean(r[:, 3:].sum(1) / r[:, 1]):.3f} ± {np.std(r[:, 3:].sum(1) / r[:, 1]):.3f}")
print("real (agh_pair_depth.txt): 0/1/2/3+ = 445 / 129 / 17 / 2;  3+ per 1-agreement 0.016")
