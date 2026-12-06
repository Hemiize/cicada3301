"""Frequency and word-position profile of every rune in the solved Liber Primus plaintext,
against the profile of the 86 doubles (second rune) in the unsolved text."""
import sys, os, math
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp, solved
from solved import S, word_spans
from collections import Counter
N = 29
ctx = {r: Counter() for r in range(N)}; freq = Counter(); total = 0
def bucket(pos, ln):
    return "single" if ln == 1 else "first" if pos == 0 else "last" if pos == ln - 1 else "mid"
for k in sorted(solved.RECIPES):
    c = lp.idx(S[k]); spans = word_spans(S[k])
    name, fn = solved.RECIPES[k]
    if fn is None:
        sc, order, kk, p = solved.solve_section3(c, spans)
    else:
        sk = solved.find_skips(c, spans, solved.KEYFN[k]) if "unencrypted" in name else []
        p = fn(c, sk)
    for a, b in spans:
        for i in range(a, b):
            ctx[p[i]][bucket(i - a, b - a)] += 1; freq[p[i]] += 1; total += 1
obs = Counter(); n_dbl = 0; allpos = Counter(); runes = 0
for k in range(7, 16):
    c = lp.idx(S[k]); spans = word_spans(S[k])
    for a, b in spans:
        for i in range(a, b):
            allpos[bucket(i - a, b - a)] += 1; runes += 1
            if i > 0 and c[i] == c[i - 1]:
                obs[bucket(i - a, b - a)] += 1; n_dbl += 1
B = ["single", "first", "mid", "last"]
print(f"solved plaintext: {total} runes; doubles: {n_dbl}: {dict(obs)}")
print("positions of all unsolved runes:", {b: round(allpos[b] / runes, 3) for b in B})
base = sum(obs[b] * math.log(allpos[b] / runes) for b in B if obs[b])
print("rune  freq in solved LP   expected doubles if it were the special rune   profile (single/first/mid/last)   log-likelihood against random positions")
rows = []
for r in range(N):
    t = sum(ctx[r].values())
    if not t:
        rows.append((-999, lp.LAT[r], 0, 0, {})); continue
    ll = sum(obs[b] * math.log((ctx[r][b] + 0.5) / (t + 2)) for b in B if obs[b]) - base
    rows.append((ll, lp.LAT[r], freq[r] / total, freq[r] / total * 12956, {b: round(ctx[r][b] / t, 2) for b in B}))
for ll, name, f, e, d in sorted(rows, key=lambda x: x[2]):
    print(f"  {name:3s} {f:.4f}  {e:6.0f}   {d}   {ll:+7.1f}")
