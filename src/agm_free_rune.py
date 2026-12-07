"""Free / check rune test.  If one place of each even-sum word were chosen freely to set the parity, the
five-apart pairs that touch that place would sit at chance (3.45 %) while the others sit at the English
rate.  Rates of equal five-apart pairs in even-sum words split by which place the pair touches (first rune,
last rune, place 4/5, the rest), against English (Emerson, plain spelling) words of the same lengths with
the same split, and against odd-sum words.  Planted control: English words where the last letter is replaced
by a random rune chosen to make the sum even (after a period-5 additive key)."""
import sys, os; sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, lp, cumsum_key as CK
from words2 import text_words, plain_spell
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L)
ws = np.add.reduceat(c, first); beta = ws % 2
words = [c[first[i]:first[i] + L[i]] for i in range(nw)]
ev = [x for x, b in zip(words, beta) if b == 0]; od = [x for x, b in zip(words, beta) if b == 1]
rng = np.random.default_rng(7)
CATS = ["touches first rune", "touches last rune", "touches neither"]
def split(wl):
    e = np.zeros(3); n = np.zeros(3)
    for x in wl:
        l = len(x)
        for j in range(l - 5):
            k = 0 if j == 0 else (1 if j + 5 == l - 1 else 2)
            if j == 0 and j + 5 == l - 1: k = 0  # length 6: both; count as first
            e[k] += x[j] == x[j + 5]; n[k] += 1
    return e, n
def bylen(wl):
    out = {}
    for x in wl:
        if len(x) >= 6: out.setdefault(len(x), []).append(x)
    return out
tw = [np.array(plain_spell(x)) for x in text_words("data/texts/emerson_essays1.txt")]
tw = [x for x in tw if len(x) >= 6]
TB = bylen(tw)
def english_matched(wl, reps=20):
    # English words drawn with the same length counts as wl
    cnt = {l: len(v) for l, v in bylen(wl).items()}
    E = np.zeros(3); N = np.zeros(3)
    for _ in range(reps):
        sample = []
        for l, k in cnt.items():
            pool = TB.get(l, [])
            if pool: sample += [pool[i] for i in rng.integers(0, len(pool), k)]
        e, n = split(sample); E += e; N += n
    return E / N
for nm, wl in (("even-sum", ev), ("odd-sum", od)):
    e, n = split(wl); en = english_matched(wl)
    print(f"{nm} words:")
    for k in range(3):
        print(f"   {CATS[k]:20s} {int(e[k]):3d}/{int(n[k]):4d} = {100*e[k]/n[k]:5.2f} %   English same split {100*en[k]:5.2f} %   chance 3.45 %")
# by pair start place j in even words vs English
print("even-sum words by start place j of the pair (counted from the word start / from the end):")
for frm in ("start", "end"):
    row = []
    for jj in range(5):
        e = n = 0; ee = [];
        for x in ev:
            l = len(x)
            for j in range(l - 5):
                key = j if frm == "start" else (l - 1 - (j + 5))
                if key == jj: e += x[j] == x[j + 5]; n += 1
        ref = []
        for x in tw[:60000]:
            l = len(x)
            for j in range(l - 5):
                key = j if frm == "start" else (l - 1 - (j + 5))
                if key == jj: ref.append(x[j] == x[j + 5])
        row.append(f"{jj}: {int(e)}/{n} ({100*e/max(n,1):.1f} %, Eng {100*np.mean(ref):.1f} %)")
    print(f"   from the {frm}: " + "  ".join(row))
# planted control: English words + period-5 key per word; the last letter replaced to fix parity even
ctrl = []
for x in [tw[i] for i in rng.integers(0, len(tw), 1200)]:
    k = rng.integers(0, 29, 5); y = (x + k[np.arange(len(x)) % 5]) % 29
    if y.sum() % 2:
        while True:
            r = rng.integers(0, 29)
            if (y[:-1].sum() + r) % 2 == 0: y[-1] = r; break
    ctrl.append(y)
e, n = split(ctrl); print("control (last rune free, chosen to make the sum even): " + "  ".join(f"{CATS[k]} {100*e[k]/n[k]:.2f} %" for k in range(3)))
