"""agx: calibrate the strength parameter of each model family so that the total sharing excess
(even-sum words, places 0-4, up to six even-sum words apart) is near the real +142.  4 texts per
grid point, 30 null deals each."""
import sys, os
sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, agx_lib as A, agx_models as G
rng = np.random.default_rng(5)
GRID = [
    ("sticky/A", G.Sticky, "q", [0.5, 0.6, 0.7, 0.8], {}, "prose", 0),
    ("sticky/A shuf", G.Sticky, "q", [0.5, 0.6, 0.7, 0.8], {}, "shuf", 0),
    ("sticky/T", G.Sticky, "q", [0.45, 0.55, 0.65], {"per": "T"}, "prose", 0),
    ("sticky/T shuf", G.Sticky, "q", [0.45, 0.55, 0.65], {"per": "T"}, "shuf", 0),
    ("lencons/A shuf", G.LenCons, "q", [0.6, 0.75, 0.9], {}, "shuf", 0),
    ("lencons/T shuf", G.LenCons, "q", [0.75, 0.85, 0.95], {"per": "T"}, "shuf", 0),
    ("endplace/A shuf", G.EndPlace, "q", [0.5, 0.65, 0.8], {}, "shuf", 0),
    ("index n-L shuf", G.Index, "sh", [1.0], {"a": -1, "b": 0}, "shuf", 0),
    ("index n-(j+1)L shuf", G.Index, "sh", [1.0], {"a": 0, "b": -1}, "shuf", 0),
    ("index n/3-(j+1)L shuf", G.Index, "sh", [1.0], {"a": 0, "b": -1, "m": 3}, "shuf", 0),
    ("index n/3-L shuf", G.Index, "sh", [1.0], {"a": -1, "b": 0, "m": 3}, "shuf", 0),
    ("growword shuf", G.GrowWord, "q", [0.7, 0.9, 1.0], {}, "shuf", 0),
    ("seg shuf", G.Seg, "f", [0.15, 0.25], {}, "shuf", 0),
    ("sticky/A shuf dodge.3", G.Sticky, "q", [0.7, 0.8], {}, "shuf", 0.3),
]
for nm, cls, par, vals, kw, pm, dg in GRID:
    for v in vals:
        k2 = dict(kw); k2[par] = v
        ex = [A.fp(G.generate(rng, cls, k2, pm, dg), nperm=30, rng=rng)["E_all_exc"] for _ in range(4)]
        print(f"{nm:24s} {par}={v:<5}  E_all_exc {np.mean(ex):7.1f} +- {np.std(ex):5.1f}", flush=True)
