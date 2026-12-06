"""Homophonic steps?  If the plaintext is carried by the step d_i = c_i - c_(i-1) through a fixed
(possibly many-to-one) table, the stream of steps is a homophonic substitution of English: its
single-value histogram can be flat, but consecutive steps are dependent.  Test: chi-square of the
table (d_i, d_(i+g)) against independence for g = 1..6, in the unsolved text, against shuffles
and a control (English through a random homophonic step table plus 10 % null runes)."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
from fingerprint import prose_corpus
N = 29
rng = np.random.default_rng(12)

def chi(d, g):
    a, b = d[:-g], d[g:]
    t = np.zeros((N, N)); np.add.at(t, (a, b), 1)
    e = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / t.sum()
    m = e > 0
    return ((t - e) ** 2 / np.where(m, e, 1))[m].sum()

def report(name, secs):
    out = []
    for g in range(1, 7):
        x = 0.0; sh = np.zeros(40)
        for c in secs:
            d = (c[1:] - c[:-1]) % N
            x += chi(d, g)
            for r in range(40):
                # null: shuffle the steps (keeps the histogram, the missing zero included)
                sh[r] += chi(rng.permutation(d), g)
        out.append(f"g={g}: {x:.0f} (z {(x - sh.mean()) / sh.std():+.1f})")
    print(name + ": " + "; ".join(out)); sys.stdout.flush()

secs = [np.array(lp.idx(S[k])) for k in range(7, 16) if len(lp.idx(S[k])) > 100]
report("unsolved text, per section summed", secs)
whole = np.concatenate(secs)
report("unsolved text, whole", [whole])
# control: homophonic step table: 28 step values shared out among the 22 letters by frequency
eng = np.array(prose_corpus("letters", "test")[:11500])
freq = np.bincount(eng, minlength=N).astype(float); letters = np.nonzero(freq)[0]
share = np.ones(len(letters), int)
while share.sum() < 28:
    share[np.argmax(freq[letters] / share)] += 1
steps = rng.permutation(np.arange(1, 29)); table = {}; pos = 0
for L, n in zip(letters, share):
    table[L] = steps[pos:pos + n]; pos += n
c = [int(rng.integers(0, N))]
for p in eng:
    if rng.random() < 0.10:
        c.append(int(rng.integers(0, N)))
    c.append((c[-1] + int(rng.choice(table[p]))) % N)
c = np.array(c)
print(f"control: {len(c)} runes, doubles {int((c[1:] == c[:-1]).sum())}, IoC of steps {np.sum(np.bincount((c[1:]-c[:-1]) % N, minlength=N)**2) / len(c)**2 * N:.3f}")
report("control (homophonic steps, 10 % nulls)", [c])
