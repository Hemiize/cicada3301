import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.argv = ["x"]
import numpy as np
import expr_sweep as e
N = 29
rng = np.random.default_rng(int(os.environ.get("SEED", "5")))
for wname in ("sec 7", "sec 12"):
    for w, s1, s3, k1, k3 in e.PRE:
        if w != wname:
            continue
        for v, sym, kap in (("V1", s1, k1), ("V3", s3, k3)):
            n = len(sym); zs = []
            B = 4000
            for _ in range(250):
                K = rng.integers(0, N, (B, n))
                g = np.bincount((K + (np.arange(B) * N)[:, None]).ravel(), minlength=B * N).reshape(B, N).astype(np.float64)
                pairs = ((g * g).sum(1) - n) / 2
                h = np.bincount((K + sym[None, :] + (np.arange(B) * N * N)[:, None]).ravel(), minlength=B * N * N).reshape(B, N * N).astype(np.float64)
                co = ((h * h).sum(1) - n) / 2
                zs.append((co - pairs * kap) / np.sqrt(pairs * kap * (1 - kap)))
            z = np.concatenate(zs)
            qs = [np.mean(z > t) for t in (3, 4, 4.5, 5, 5.5, 6)]
            print(f"{wname} {v}: {len(z)} random keys: mean {z.mean():+.3f} sd {z.std():.3f} max {z.max():.2f}; P(z>3) {qs[0]:.2e} (normal 1.3e-3), P(z>4) {qs[1]:.2e} (3.2e-5), P(z>4.5) {qs[2]:.2e} (3.4e-6), P(z>5) {qs[3]:.2e} (2.9e-7), P(z>5.5) {qs[4]:.2e}, P(z>6) {qs[5]:.2e}")
            sys.stdout.flush()
