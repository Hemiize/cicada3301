"""Affine key with multiplier and shift from two DIFFERENT streams: c = a*p + b or c = a*(p + b),
a = s1[o + n], b = s2[o + n + e] (e = -1, 0, 1), for all ordered pairs of the main streams,
the index laws A sec, A all, B sec, R sec, R all of affine_sweep.py, e = 0 and offsets 0-300.  Score as there (z of the index of
coincidence of the deciphered runes; English gives several hundred)."""
import sys, os, time, itertools
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import affine_sweep as A
N = 29
part, parts = int(sys.argv[1]), int(sys.argv[2])
t0 = time.time()
import shift_sweep as ss
import shift_sweep3 as s3
funcs, _ = s3.build()
streams = dict(ss.STREAMS); streams.update({k: np.asarray(v) for k, v in funcs.items()})
streams = {k: (np.asarray(v) % N).astype(np.int64) for k, v in streams.items() if len(v) >= 16000}
names = sorted(streams)
pairs = [(x, y) for x in names for y in names if x != y][part::parts]
print(len(names), "streams,", len(pairs), "ordered pairs in this part"); sys.stdout.flush()
NOFF = 301; B = 150


def score2(s1, s2, n, e):
    out = np.empty((NOFF, 2))
    for st in range(0, NOFF, B):
        o = np.arange(st, min(st + B, NOFF))
        a = s1[o[:, None] + n[None, :] + 1]; b = s2[o[:, None] + n[None, :] + 1 + e]
        ia = A.INV[a]; ok = a != 0
        for f in (0, 1):
            p = ((A.C[None, :] - b) * ia) % N if f == 0 else (A.C[None, :] * ia - b) % N
            p = np.where(ok, p, N)
            t = np.bincount(((np.arange(len(o)) * (N + 1))[:, None] + p).ravel(), minlength=len(o) * (N + 1)).reshape(len(o), N + 1)[:, :N].astype(float)
            m = t.sum(1); pr = m * (m - 1) / 2
            out[st:st + len(o), f] = ((t * (t - 1)).sum(1) / 2 - pr / N) / np.sqrt(np.maximum(pr / N * (1 - 1 / N), 1e-9))
    return out


best = []
for i, (x, y) in enumerate(pairs):
    for law, n in A.LAWS.items():
        if law not in ("A sec", "A all", "B sec", "R sec", "R all"):
            continue
        if int(n.max()) + NOFF + 3 >= min(len(streams[x]), len(streams[y])):
            continue
        for e in (0,):
            z = score2(streams[x], streams[y], n, e); k = int(z.argmax())
            best.append((float(z.ravel()[k]), x, y, law, e, k // 2, ("(c-b)/a", "c/a-b")[k % 2]))
    if len(best) > 3000:
        best.sort(reverse=True); del best[300:]
    if (i + 1) % 100 == 0:
        print(f"  {i + 1}/{len(pairs)} pairs, largest z so far {max(best)[0]:.2f}  [{time.time() - t0:.0f}s]"); sys.stdout.flush()
best.sort(reverse=True)
print(f"affine pairs part {part}/{parts}: {len(pairs)} pairs x 5 laws x 2 forms, offsets 0-300; largest z:")
for z, x, y, law, e, o, form in best[:8]:
    print(f"   z = {z:6.2f}  a: {x}  b: {y} (shift {e:+d})  law {law}  offset {o}  {form}")
print(f"[{time.time() - t0:.0f}s]")
