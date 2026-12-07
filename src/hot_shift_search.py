"""Direct search on the hottest stretches: one shift per place in the word (five values, place j
and j + 5 alike), plaintext = c - k, k - c, or the same after Atbash (28 - x).  Every word of the
stretch is scored against a frequency dictionary in rune spelling (log-probability of the word,
a floor for unknown words); search place by place with a beam, scoring prefixes.
Controls: the same stretch with the runes of every place shuffled among the words (keeps the
counts at each place), and English stretches enciphered that way."""
import sys, os, math
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
from words2 import text_words, rune_spell
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = 29
# dictionary with prefix weights
pref = {}; tot = 0.0
with open(os.path.join(ROOT, "downloads", "wordfreq", "count_1w.txt"), encoding="utf-8") as f:
    for i, line in enumerate(f):
        if i >= 40000: break
        wd, n = line.split(); n = float(n)
        try: x = tuple(rune_spell(wd.upper()))
        except Exception: continue
        if not x or len(x) > 14: continue
        tot += n
        for k in range(1, len(x) + 1):
            key = (len(x), x[:k]); pref[key] = pref.get(key, 0.0) + n
lentot = {}
for (l, p), n in pref.items():
    if len(p) == 1: lentot[l] = lentot.get(l, 0.0) + n
FLOOR = math.log(1e-7)
def wscore(L, prefix):
    """log P(prefix | word length), floored"""
    v = pref.get((L, tuple(prefix)), 0.0)
    return max(math.log(v / lentot[L]) if v > 0 else -1e9, FLOOR * len(prefix) / max(L, 1) * 1.0 + FLOOR * 0.5)
MODES = {"p = c - k": lambda c, k: (c - k) % N, "p = k - c": lambda c, k: (k - c) % N}
def search(words, mode, beam=300):
    f = MODES[mode]; maxp = min(5, max(len(x) for x in words))
    cands = [((), 0.0)]
    for j in range(maxp):
        new = []
        for key, _ in cands:
            for k in range(N):
                kk = key + (k,); s = 0.0
                for x in words:
                    # decrypt as far as the key reaches: places 0..j and their echoes (place >= 5 uses place - 5), only a contiguous prefix counts
                    m = len(x) if j == 4 else min(len(x), j + 1)
                    s += wscore(len(x), [int(f(x[t], kk[t % 5])) for t in range(m)])
                new.append((kk, s))
        new.sort(key=lambda t: -t[1]); cands = new[:beam]
    return cands
def show(words, key, mode):
    f = MODES[mode]; return " ".join("-".join(lp.LAT[int(f(v, key[t % 5]))] for t, v in enumerate(x)) for x in words)
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L); ws = np.add.reduceat(c, first); beta = ws % 2
def stretch(a, b, even_only=True): return [tuple(int(v) for v in c[first[k]:first[k] + L[k]]) for k in range(a, b + 1) if (beta[k] == 0 or not even_only)]
HOT = [(1939, 1955), (96, 110), (1164, 1177), (393, 408), (850, 857), (2354, 2368), (780, 789), (2374, 2383), (2784, 2790), (1369, 1374)]
rng = np.random.default_rng(41)
def place_shuffle(words):
    out = [list(x) for x in words]
    for p in range(max(len(x) for x in words)):
        ix = [i for i, x in enumerate(words) if len(x) > p]; vals = [words[i][p] for i in ix]; rng.shuffle(vals)
        for i, v in zip(ix, vals): out[i][p] = v
    return [tuple(x) for x in out]
# control: English
E = [tuple(rune_spell(x)) for x in text_words(os.path.join(ROOT, "data", "texts", "emerson_essays1.txt"))[20000:20400]]; E = [x for x in E if x][::2]
print("control: English stretches of 10 words (every second word) under a random place key")
for t in range(3):
    pw = E[t * 10:t * 10 + 10]; key = rng.integers(0, N, 5); cw = [tuple(int((v + key[i % 5]) % N) for i, v in enumerate(x)) for x in pw]
    res = search(cw, "p = c - k"); ok = tuple(int(v) for v in key)[:len(res[0][0])] == res[0][0]
    sh = search(place_shuffle(cw), "p = c - k")
    print(f"   best score {res[0][1]:.1f} (true key found: {ok}); place-shuffled {sh[0][1]:.1f};  {show(cw, res[0][0], 'p = c - k')}")
print("hot stretches (even-sum words only), score per word in brackets:")
for a, b in HOT:
    words = stretch(a, b)
    for mode in MODES:
        res = search(words, mode); nulls = [search(place_shuffle(words), mode, beam=150)[0][1] for _ in range(12)]
        print(f"   words {a}..{b} ({len(words)} words), {mode}: best {res[0][1]:.1f} [{res[0][1] / len(words):.2f}]; place-shuffled {np.mean(nulls):.1f} ± {np.std(nulls):.1f} (best {max(nulls):.1f}); z {(res[0][1] - np.mean(nulls)) / max(np.std(nulls), 1e-9):+.1f};  {show(words, res[0][0], mode)}")
    sys.stdout.flush()
