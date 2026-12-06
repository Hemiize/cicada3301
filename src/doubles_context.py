"""Do the 86 doubled cipher runes behave like one specific plaintext rune?
Compare their (position in word, word length) pattern and frequency with every
rune's pattern in English prose (Emerson, LP spelling conventions)."""
import sys, os, re, math
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import word_spans, S
from collections import Counter

N = 29


def english_words(path):
    raw = open(path, encoding="utf-8", errors="ignore").read()
    s, e = raw.find("*** START"), raw.find("*** END")
    raw = raw[s:e].upper()
    raw = raw.replace("V", "U").replace("K", "C").replace("Q", "CW").replace("Z", "S")
    raw = raw.replace("ING", "NG").replace("IO", "IA")
    out = []
    for w in re.findall(r"[A-Z]+", raw):
        try:
            out.append(lp.word_key(w))
        except ValueError:
            pass
    return out


def bucket(pos, ln):
    where = "single" if ln == 1 else "first" if pos == 0 else "last" if pos == ln - 1 else "mid"
    return where


words = english_words(os.path.join(os.path.dirname(__file__), "..", "data", "texts", "emerson_essays1.txt"))
total = sum(len(w) for w in words)
freq = Counter(r for w in words for r in w)
ctx = {r: Counter() for r in range(N)}
allctx = Counter()
for w in words:
    for i, r in enumerate(w):
        ctx[r][bucket(i, len(w))] += 1
        allctx[bucket(i, len(w))] += 1

# doubles in the unsolved text: second rune of each equal pair
obs = {"second": Counter(), "first": Counter()}
runes = 0
n_dbl = 0
for k in range(7, 16):
    c = lp.idx(S[k]); spans = word_spans(S[k])
    where = {}
    for a, b in spans:
        for i in range(a, b):
            where[i] = bucket(i - a, b - a)
    runes += len(c)
    for i in range(1, len(c)):
        if c[i] == c[i - 1]:
            n_dbl += 1
            obs["second"][where[i]] += 1
            obs["first"][where[i - 1]] += 1
B = ["single", "first", "mid", "last"]
print(f"{n_dbl} doubles in {runes} runes = {n_dbl/runes:.4%}")
print("all cipher positions (baseline):", {b: round(allctx[b] / total, 3) for b in B})
for side in ("second", "first"):
    o = obs[side]
    print(f"\ndoubles, {side} rune of the pair:", {b: o[b] for b in B}, {b: round(o[b] / n_dbl, 3) for b in B})
    rows = []
    # baseline = any rune (doubles random w.r.t. plaintext)
    def ll(dist, tot):
        return sum(o[b] * math.log(max(dist[b], 0.5) / tot) for b in B)
    base = ll(allctx, total)
    for r in range(N):
        t = sum(ctx[r].values())
        rows.append((ll(ctx[r], t) - base, lp.LAT[r], freq[r] / total, {b: round(ctx[r][b] / t, 2) for b in B}))
    rows.sort(reverse=True)
    print("  log-likelihood gain over 'random position' (positive = fits better), rune, English freq, rune's pattern")
    for g, name, f, d in rows[:6]:
        print(f"  {g:+7.2f}  {name:3s} freq {f:.4f}  {d}")
