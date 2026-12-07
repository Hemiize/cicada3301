"""More generative models (same fingerprint and helpers as agm_gen_sim.py):
  M3S2 segments + nulls: A-key kept; if the A segment is odd, a random odd null word is written and the
       segment is re-cut with a new length (free word break) under the same key
  M7   one letter stream, mode by coin; A: segment length redrawn (same key) until the sum is even;
       B: fresh per-rune key, redrawn until odd (both classes carry plaintext)
  M1x  (again, as reference) flag with A first, B forced odd, words in shuffled order"""
import sys, os; sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "agm_gen_sim.py"), encoding="utf-8").read()
exec(src.split("MODELS = {")[0])
rng = np.random.default_rng(59)
def M3S2():
    ks = KeyStream(); out = []; prev = -1
    sp = int(rng.integers(0, len(stream) - 30000))
    while len(out) < NW:
        A = ks.get()
        while len(out) < NW:
            l = eng_len(); p = stream[sp:sp + l]; y = encA(p, A, prev)
            if y.sum() % 2 == 0: out.append(y); prev = y[-1]; sp += l; break
            while True:
                z = encB(np.zeros(eng_len(), int), prev)
                if z.sum() % 2: break
            out.append(z); prev = z[-1]
    return out
def M7():
    ks = KeyStream(); out = []; prev = -1
    sp = int(rng.integers(0, len(stream) - 30000))
    while len(out) < NW:
        if rng.random() < .5:
            A = ks.get()
            for _ in range(200):
                l = eng_len(); y = encA(stream[sp:sp + l], A, prev)
                if y.sum() % 2 == 0: break
        else:
            l = eng_len()
            while True:
                y = encB(stream[sp:sp + l], prev)
                if y.sum() % 2: break
        out.append(y); prev = y[-1]; sp += len(y)
    return out
MODELS = {"M3S2": M3S2, "M7": M7, "M1x": lambda: M1(True)}
real = fingerprint(real_words); keys = list(real)
print("stat           real   " + "  ".join(f"{m:>13s}" for m in MODELS))
rows = {k: [] for k in keys}
for m, fn in MODELS.items():
    fs = [fingerprint(fn()) for _ in range(8)]
    for k in keys: rows[k].append((np.mean([f[k] for f in fs]), np.std([f[k] for f in fs])))
for k in keys:
    print(f"{k:12s} {real[k]:7.3f}  " + "  ".join(f"{mu:7.3f}±{sd:5.3f}" for mu, sd in rows[k]))
