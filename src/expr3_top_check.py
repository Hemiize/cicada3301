"""Check of the largest value of the steps pass of expr3_word_sweep.py (6.69: lpf(semiprime_n) +
sopfr(semiprime_n), offset 152, law E).  The statistic is a chi-square on a table with some thin
rows, so its tail is heavier than normal.  Empirical tail: the same key against the cipher steps
in 20,000 random orders; and the value on each section separately."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_a = sys.argv; sys.argv = ["x", "control_noop"]
import expr3_word_sweep as X
e = X.e; N = 29
l1 = e.gen_level1()
s = ((l1["lpf(semiprime_n)"][:X.NEED] % N) + (l1["sopfr(semiprime_n)"][:X.NEED] % N)) % N
s = s.astype(np.int64)
C = X.C; d = np.zeros(len(C), dtype=np.int64); d[1:] = (C[1:] - C[:-1]) % N; ok = d > 0
c = d[ok]; n = X.IDX["E"][ok]
z = X.tab(s, c, n, 301)
print(f"raw z at offset 152: {z[152]:.2f}; all 301 offsets: mean {z.mean():+.2f}, sd {z.std():.2f}, second largest {np.sort(z)[-2]:.2f}")
h = np.bincount(s[152 + n], minlength=N)
print("key values used at offset 152 (count per value):", h.tolist())
rng = np.random.default_rng(1); key = s[152 + n]; col = np.bincount(c, minlength=N).astype(float); nr = len(c)


def stat(cc):
    t = np.bincount(key * N + cc, minlength=N * N).reshape(N, N).astype(float); row = t.sum(1, keepdims=True); ex = row * col[None, :] / nr
    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.where(ex > 0, (t - ex) ** 2 / ex, 0).sum()
    df = ((row[:, 0] > 0).sum() - 1) * (N - 1)
    return (x - df) / np.sqrt(2 * df)


real = stat(c); sims = np.array([stat(rng.permutation(c)) for _ in range(20000)])
print(f"same key, cipher steps in random order (20,000): mean {sims.mean():+.2f}, sd {sims.std():.2f}, largest {sims.max():.2f}; share at or above the real value {real:.2f}: {(sims >= real).mean():.5f}")
# per section
pos = 0; w0 = 0
from solved import S
import lp
from words2 import word_spans2
allc = []; secid = []
for k in range(7, 16):
    L = len(lp.idx(S[k])); secid += [k] * L
secid = np.array(secid)[ok]
for k in range(7, 16):
    m = secid == k
    if m.sum() < 300:
        continue
    cc = c[m]; kk = key[m]; colk = np.bincount(cc, minlength=N).astype(float)
    t = np.bincount(kk * N + cc, minlength=N * N).reshape(N, N).astype(float); row = t.sum(1, keepdims=True); ex = row * colk[None, :] / m.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.where(ex > 0, (t - ex) ** 2 / ex, 0).sum()
    df = ((row[:, 0] > 0).sum() - 1) * ((colk > 0).sum() - 1)
    print(f"   section {k:2d}: {m.sum():5d} steps, z {(x - df) / np.sqrt(2 * df):+.2f}")

print("--- structure of the table at offset 152")
t = np.bincount(key * N + c, minlength=N * N).reshape(N, N).astype(float); row = t.sum(1, keepdims=True); ex = row * col[None, :] / nr
contrib = np.where(ex > 0, (t - ex) ** 2 / ex, 0)
rc = contrib.sum(1); print("chi-square per key value (27 degrees each; steps 1..28):", " ".join(f"{v:.0f}" for v in rc))
print("largest cells (key value, step, found, expected):", [(int(a), int(b), int(t[a, b]), round(float(ex[a, b]), 1)) for a, b in sorted(((a, b) for a in range(N) for b in range(1, N)), key=lambda ab: -contrib[ab])[:8]])
for nm, v in (("step - key", (c - key) % N), ("step + key", (c + key) % N)):
    h = np.bincount(v, minlength=N); print(f"{nm}: chi-square against flat {((h - nr / N) ** 2 / (nr / N)).sum():.1f} on 28")
inv = np.array([pow(int(a), -1, N) if a else 0 for a in range(N)])
m = key > 0
for nm, v in (("step * key", (c[m] * key[m]) % N), ("step / key", (c[m] * inv[key[m]]) % N)):
    h = np.bincount(v, minlength=N)[1:]; e_ = m.sum() / 28; print(f"{nm}: chi-square against flat {((h - e_) ** 2 / e_).sum():.1f} on 27")
# neighbours of the stream: the same sum with other offsets was shown; other laws at offset 152
for law in "RAED":
    zz = X.tab(s, c, X.IDX[law][ok], 301, X.PLACE[ok] if law == "D" else None)
    print(f"law {law}: at offset 152 {zz[152]:+.2f}; largest {zz.max():+.2f} at offset {int(zz.argmax())}")
# the two halves of the text
half = len(c) // 2
for nm, sl in (("first half", slice(0, half)), ("second half", slice(half, None))):
    sims2 = []
    cc = c[sl]; kk = key[sl]; colk = np.bincount(cc, minlength=N).astype(float)
    def st(cc_):
        t = np.bincount(kk * N + cc_, minlength=N * N).reshape(N, N).astype(float); row = t.sum(1, keepdims=True); ex = row * colk[None, :] / len(cc_)
        with np.errstate(divide="ignore", invalid="ignore"):
            x = np.where(ex > 0, (t - ex) ** 2 / ex, 0).sum()
        return x
    r = st(cc); sm = np.array([st(rng.permutation(cc)) for _ in range(3000)])
    print(f"{nm}: chi-square {r:.0f}, shuffled {sm.mean():.0f} +- {sm.std():.0f}, z {(r - sm.mean()) / sm.std():+.2f}")

print("--- variants of the index law (same stream, steps): index = word number + (place mod m)")
wnum = X.IDX["D"][ok]; pl = (X.IDX["E"] - X.IDX["D"])[ok]          # place mod 5
# full place inside the word
full = []
for k in range(7, 16):
    for a, b in word_spans2(S[k]):
        full.append(np.arange(b - a))
full = np.concatenate(full)[ok]
for m in (1, 2, 3, 4, 5, 6, 7, 99):
    n2 = wnum + (full % m if m < 99 else full)
    zz = X.tab(s, c, n2, 301)
    print(f"   m = {m if m < 99 else 'none'}: at offset 152 {zz[152]:+.2f}; largest {zz.max():+.2f} at offset {int(zz.argmax())}")
print("   only runes at places 0-4 of their word (same index under every m >= 5):")
sel = full < 5
zz = X.tab(s, c[sel], (wnum + full)[sel], 301); print(f"      at offset 152 {zz[152]:+.2f}; largest {zz.max():+.2f} at offset {int(zz.argmax())}  ({sel.sum()} steps)")
sel = full >= 5
zz = X.tab(s, c[sel], (wnum + full % 5)[sel], 301); print(f"   only runes at places 5+: at offset 152 {zz[152]:+.2f}  ({sel.sum()} steps)")
