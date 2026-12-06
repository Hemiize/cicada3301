"""What do two runes of one word that stand five apart have in common?
If place j and place j + 5 of a word are enciphered with the same ADDITIVE alphabet (c = p + k or
c = k - p in gematria order), the difference c_(j+5) - c_j equals +-(p_(j+5) - p_j): the whole
difference histogram of such pairs - not only the value 0 - carries the profile of English
plaintext pairs five apart inside a word.  With mixed alphabets only the value 0 is raised.
1. Fitted share of the English profile in the within-word pair histogram at distance 1-9:
   difference, negated difference, sum, and ratio of (index + 1).  The value 0 (the echo itself)
   left out and included.
2. One number per word as a shift of five fixed alphabets (c = T_j[p] + s_w): then the difference
   between two places a < b of the same word has a fixed non-flat distribution for every pair of
   places.  Chi-square of the difference histogram and of the joint table (c_a, c_b) per place pair."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from solved import S
from words2 import word_spans2, text_words, rune_spell
N = 29
rng = np.random.default_rng(6)
CW = []
for k in range(7, 16):
    c = np.array(lp.idx(S[k]))
    CW += [c[a:b] for a, b in word_spans2(S[k])]
EW = []
for w in text_words(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "texts", "emerson_essays1.txt"))[30:]:
    try:
        EW.append(np.array(rune_spell(w)))
    except ValueError:
        pass
INV = np.array([pow(x, -1, N) if x % N else 0 for x in range(N)])
OPS = {"difference c_b - c_a": lambda a, b: (b - a) % N, "negated difference": lambda a, b: (a - b) % N, "sum": lambda a, b: (a + b) % N,
       "ratio (c_b + 1) / (c_a + 1), pairs with index 28 left out": None}


def pairs(words, lag):
    a = np.concatenate([w[:-lag] for w in words if len(w) > lag]); b = np.concatenate([w[lag:] for w in words if len(w) > lag])
    return a, b


def hist(words, lag, op):
    a, b = pairs(words, lag)
    if OPS[op] is None:
        m = (a != 28) & (b != 28)
        v = ((b[m] + 1) * INV[(a[m] + 1) % N]) % N
        return np.bincount(v, minlength=N)[1:].astype(float), 1
    return np.bincount(OPS[op](a, b), minlength=N).astype(float), 0


def fit(obs, q, sel):
    o = obs[sel] / obs[sel].sum(); qq = q[sel] / q[sel].sum(); u = 1.0 / len(o); x = qq - u
    lam = float((x * (o - u)).sum() / (x * x).sum())
    sims = rng.multinomial(int(obs[sel].sum()), np.full(len(o), u), size=4000) / obs[sel].sum()
    return lam, float(((sims - u) @ x / (x * x).sum()).std())


print(f"{len(CW)} cipher words, {len(EW)} English words (Emerson, rune spelling)")
print("1. share of the English within-word pair profile in the cipher pair histogram (1 = pure English profile)")
for op in OPS:
    print(f"  {op}")
    for lag in range(1, 10):
        obs, off = hist(CW, lag, op); q, _ = hist(EW, lag, op)
        allv = np.arange(len(obs)); non0 = allv[1:] if (off == 0 and op != "sum") else allv[1:] if off == 1 else allv
        l1, s1 = fit(obs, q, non0); l2, s2 = fit(obs, q, allv)
        print(f"    distance {lag}: {int(obs.sum()):5d} pairs; echo value left out {l1:+.3f} +- {s1:.3f} (z {l1 / s1:+.1f}); all values {l2:+.3f} +- {s2:.3f} (z {l2 / s2:+.1f})")

# control: English words, five additive alphabets per word (new for every word), 10 % fillers
ctl = []
for w in EW[:len(CW) * 2]:
    key = rng.integers(0, N, 5)
    out = [(int(rng.integers(0, N)) if rng.random() < 0.10 else int((p + key[j % 5]) % N)) for j, p in enumerate(w)]
    ctl.append(np.array(out))
ctl = [w for w in ctl][:len(CW)]
print("  control (English, five fresh additive alphabets per word, 10 % fillers), difference:")
for lag in (4, 5, 6):
    obs, _ = hist(ctl, lag, "difference c_b - c_a"); q, _ = hist(EW, lag, "difference c_b - c_a")
    l1, s1 = fit(obs, q, np.arange(1, N)); l2, s2 = fit(obs, q, np.arange(N))
    print(f"    distance {lag}: {int(obs.sum()):5d} pairs; echo value left out {l1:+.3f} +- {s1:.3f} (z {l1 / s1:+.1f}); all values {l2:+.3f} +- {s2:.3f} (z {l2 / s2:+.1f})")

print("2. place pairs (a, b) inside a word: z of the chi-square of the difference histogram / of the sum histogram / of the joint table")
rows = []
for a in range(0, 9):
    for b in range(a + 1, 10):
        x = np.array([w[a] for w in CW if len(w) > b]); y = np.array([w[b] for w in CW if len(w) > b])
        if len(x) < 150:
            continue
        zs = []
        for v in ((y - x) % N, (y + x) % N):
            h = np.bincount(v, minlength=N).astype(float)
            if b - a == 1 and v is not None and zs == []:
                h = h[1:]
            e = h.sum() / len(h); zs.append(((h - e) ** 2 / e).sum()); zs[-1] = (zs[-1] - (len(h) - 1)) / np.sqrt(2 * (len(h) - 1))
        t = np.bincount(x * N + y, minlength=N * N).reshape(N, N).astype(float)
        if b - a == 1:
            np.fill_diagonal(t, 0)
        e = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / t.sum()
        if b - a == 1:
            np.fill_diagonal(e, 0); e *= t.sum() / e.sum()
        m = e > 0; chi = ((t[m] - e[m]) ** 2 / e[m]).sum(); df = 28 * 28 - (N if b - a == 1 else 0)
        rows.append((a, b, len(x), zs[0], zs[1], (chi - df) / np.sqrt(2 * df)))
for r in rows:
    print(f"   places {r[0]},{r[1]}: {r[2]:5d} words; difference z {r[3]:+.2f}, sum z {r[4]:+.2f}, joint table z {r[5]:+.2f}")
z = np.array([[r[3], r[4], r[5]] for r in rows])
print(f"   {len(rows)} place pairs: mean z difference {z[:, 0].mean():+.2f}, sum {z[:, 1].mean():+.2f}, joint {z[:, 2].mean():+.2f}; largest {z.max():.2f}")
# control for part 2: five fixed mixed alphabets, one random shift per word, 10 % fillers
TAB = np.array([rng.permutation(N) for _ in range(5)])
ctl = []
for w in EW[:len(CW)]:
    s = int(rng.integers(0, N))
    ctl.append(np.array([(int(rng.integers(0, N)) if rng.random() < 0.10 else int((TAB[j % 5][p] + s) % N)) for j, p in enumerate(w)]))
zc = []
for a in range(0, 4):
    for b in range(a + 1, 5):
        x = np.array([w[a] for w in ctl if len(w) > b]); y = np.array([w[b] for w in ctl if len(w) > b])
        h = np.bincount((y - x) % N, minlength=N).astype(float); e = h.sum() / N
        zc.append((((h - e) ** 2 / e).sum() - 28) / np.sqrt(56))
print(f"   control (five fixed mixed alphabets + one shift per word, 10 % fillers): difference z for places below 5: {' '.join(f'{v:.1f}' for v in zc)}")
