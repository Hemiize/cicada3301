"""Are odd-sum words periodic words under an extra in-word feedback layer?  For in-word transforms
T(c)_j = c_j - a*c_{j-g} (g = 1, 2; a = 1..28), T(c)_j = c_j + c_{j-1} + ... (running sums with weights),
and T(c)_j = c_j - a*j (progressive), the five-apart echo of T applied to the odd-sum words, against the
best of the same scan on surrogate odd words (the odd-sum words with their runes dealt at random among
odd-sum words of the same length, keeping nothing but lengths and parity), 200 surrogates.
Planted control: English words (plain spelling) under a period-5 key, then c_j += 7*c_{j-1} (cipher
feedback) inside each word; keep odd-sum words."""
import sys, os; sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cumsum_key as CK
from words2 import text_words, plain_spell
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L)
beta = np.add.reduceat(c, first) % 2; rng = np.random.default_rng(43)
words = [c[first[i]:first[i] + L[i]] for i in range(nw)]
od = [x for x, b in zip(words, beta) if b == 1 and len(x) >= 7]
ev = [x for x, b in zip(words, beta) if b == 0 and len(x) >= 7]
TF = []
for g in (1, 2):
    for a in range(1, 29): TF.append((f"c_j - {a} c_(j-{g})", g, a))
def tf_apply(x, g, a):
    return (x[g:] - a * x[:-g]) % 29
def scan(wl):
    out = []
    for nm, g, a in TF:
        e = n = 0
        for x in wl:
            y = tf_apply(x, g, a)
            if len(y) > 5: e += int((y[5:] == y[:-5]).sum()); n += len(y) - 5
        out.append(e / n)
    # inverse feedback (c is the running result): p'_j = c_j - a*c_(j-1) covers it; also running sums
    for a in range(1, 29):
        e = n = 0
        for x in wl:
            y = np.zeros(len(x), int); acc = 0
            for j, v in enumerate(x): acc = (a * acc + v) % 29; y[j] = acc
            e += int((y[5:] == y[:-5]).sum()); n += len(y) - 5
        out.append(e / n)
    return np.array(out)
names = [t[0] for t in TF] + [f"running y_j = {a} y_(j-1) + c_j" for a in range(1, 29)]
def surrogate(wl):
    out = []
    for x in wl:
        while True:
            y = rng.integers(0, 29, len(x))
            if y.sum() % 2 == x.sum() % 2 and not (y[1:] == y[:-1]).any(): break
        out.append(y)
    return out
for label, wl in (("odd-sum words (len >= 7)", od), ("even-sum words (len >= 7)", ev)):
    r = scan(wl); nl = np.array([scan(surrogate(wl)).max() for _ in range(100)])
    top = np.argsort(-r)[:5]
    print(f"{label}: {len(wl)} words; best transforms: " + "; ".join(f"{names[t]} {100*r[t]:.2f} %" for t in top))
    print(f"   best of scan {100*r.max():.2f} %; surrogates' best {100*nl.mean():.2f} ± {100*nl.std():.2f} % (max {100*nl.max():.2f}); P {np.mean(nl >= r.max()):.3f}")
tw = [np.array(plain_spell(x)) for x in text_words("data/texts/emerson_essays1.txt")]; tw = [x for x in tw if len(x) >= 7]
ctrl = []
for x in [tw[i] for i in rng.integers(0, len(tw), 3000)]:
    k = rng.integers(0, 29, 5); y = (x + k[np.arange(len(x)) % 5]) % 29
    z = y.copy()
    for j in range(1, len(z)): z[j] = (y[j] + 7 * z[j - 1]) % 29
    if z.sum() % 2: ctrl.append(z)
ctrl = ctrl[:len(od)]
r = scan(ctrl); print(f"control (feedback 7, {len(ctrl)} words): best {names[int(r.argmax())]} {100*r.max():.2f} %")
