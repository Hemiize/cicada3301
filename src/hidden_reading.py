"""Is a message hidden as a SELECTION of runes or words, with the rest as noise?
"Its words are the map, their meaning is the road, and their numbers are the direction."
1. Real words standing in clear: share of cipher words (length >= 4) that are dictionary words,
   under each of the 29 shifts and Atbash + shift, against the same text with the runes shuffled.
2. Walks steered by the numbers: start at rune s, read it, jump ahead by a number taken from it
   (rune index + 1, Gematria prime, prime mod 29 ...), read again ...  Score: index of coincidence
   and rune-count chi-square of the runes read (English: IoC about 1.7; 280 runes read give z ~ 8).
3. Word walks: the Gematria sum of the word read tells how many words to skip; the same scores for
   the first runes / all runes of the words read.
4. Fixed selections: every k-th rune, the j-th rune of every word, of every k-th word."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from solved import S
from words2 import word_spans2
from bigdict import DICT
N = 29
PR = np.array(lp.PRIME)
rng = np.random.default_rng(1)
secs = [7, 8, 9, 11, 12, 13, 14, 15]
C = {k: np.array(lp.idx(S[k])) for k in secs}
W = {k: word_spans2(S[k]) for k in secs}
call = np.concatenate([C[k] for k in secs])
wall = []
for k in secs:
    wall += [C[k][a:b] for a, b in W[k]]


def iocz(x):
    x = np.asarray(x); n = len(x)
    if n < 30:
        return 0.0
    t = np.bincount(x, minlength=N).astype(float); pairs = n * (n - 1) / 2
    return float(((t * (t - 1)).sum() / 2 - pairs / N) / np.sqrt(pairs / N * (1 - 1 / N)))


# 1. words in clear
def hits(words):
    out = np.zeros(58, int)
    for w in words:
        if len(w) < 4:
            continue
        for t in range(29):
            if tuple(((w + t) % N).tolist()) in DICT:
                out[t] += 1
            if tuple(((28 - w + t) % N).tolist()) in DICT:
                out[29 + t] += 1
    return out
h = hits(wall)
sh = []
for _ in range(20):
    perm = rng.permutation(call); p = 0; ws = []
    for w in wall:
        ws.append(perm[p:p + len(w)]); p += len(w)
    sh.append(hits(ws))
sh = np.array(sh)
nlong = sum(1 for w in wall if len(w) >= 4)
print(f"1. dictionary words among the {nlong} cipher words of 4+ runes, best of 58 readings (29 shifts, Atbash + 29 shifts):")
print(f"   real text: most hits {h.max()} (reading {int(h.argmax())}), unshifted {h[0]};  shuffled runes: most hits {sh.max(1).mean():.1f} +- {sh.max(1).std():.1f}, unshifted {sh[:, 0].mean():.1f}")
longhit = [(len(w), "".join(lp.LAT[x] for x in w)) for w in wall if len(w) >= 5 and tuple(w.tolist()) in DICT]
print(f"   unshifted dictionary words of 5+ runes: {longhit}")

# 2. rune walks
STEP = {"index + 1": np.arange(1, 30), "prime": PR, "prime mod 29 (0 -> 29)": np.where(PR % N == 0, 29, PR % N), "29 - index": 29 - np.arange(29),
        "prime - 1": PR - 1, "index + 2": np.arange(2, 31), "prime mod 28 + 1": PR % 28 + 1}
print("2. walks steered by the rune read (jump = number of the rune); largest IoC z over all starts, with the expectation for random text:")
def walk_scores(c, step):
    n = len(c); nxt = np.arange(n) + step[c]
    zs = []
    for s0 in range(min(n, 120)):
        pos = []; p = s0
        while p < n:
            pos.append(p); p = nxt[p]
        zs.append((iocz(c[pos]), len(pos), s0))
    return max(zs)
for name, st in STEP.items():
    for label, texts in (("each section", [C[k] for k in secs]), ("whole text", [call])):
        best = max(walk_scores(c, st) for c in texts)
        ctl = [max(walk_scores(rng.permutation(c), st) for c in texts)[0] for _ in range(5)]
        print(f"   {name:24s} {label:12s} z = {best[0]:5.2f} ({best[1]} runes read, start {best[2]})   shuffled: {np.mean(ctl):.2f} +- {np.std(ctl):.2f}")

# 3. word walks
print("3. word walks (skip = number of the word read); IoC z of the first runes / of all runes of the words read:")
def wsum(w, kind):
    if kind == "rune sum": return int(w.sum())
    if kind == "prime sum": return int(PR[w].sum())
    if kind == "length": return len(w)
    if kind == "first rune + 1": return int(w[0]) + 1
    if kind == "last rune + 1": return int(w[-1]) + 1
for kind in ("rune sum", "prime sum", "length", "first rune + 1", "last rune + 1"):
    for mod in (0, 5, 7, 10, 29):
        def run(words):
            best = (-9, 0, 0, 0)
            for s0 in range(min(len(words), 40)):
                p = s0; sel = []
                while p < len(words):
                    sel.append(p); v = wsum(words[p], kind); p += (v % mod + 1) if mod else max(v, 1)
                if len(sel) < 25:
                    continue
                z1 = iocz([int(words[i][0]) for i in sel]); z2 = iocz(np.concatenate([words[i] for i in sel]))
                best = max(best, (max(z1, z2), z1, z2, len(sel)))
            return best
        b = run(wall)
        if b[0] < -8:
            continue
        perm = rng.permutation(call); p = 0; ws = []
        for w in wall:
            ws.append(perm[p:p + len(w)]); p += len(w)
        print(f"   {kind:15s} mod {mod:2d}: first runes z {b[1]:5.2f}, all runes z {b[2]:5.2f} ({b[3]} words read)   shuffled: {run(ws)[0]:.2f}")

# 4. fixed selections
print("4. fixed selections, largest IoC z:")
best = max((iocz(call[r::k]), k, r) for k in range(2, 120) for r in range(k))
ctl = rng.permutation(call); bc = max((iocz(ctl[r::k]), k, r) for k in range(2, 120) for r in range(k))
print(f"   every k-th rune (k 2-119, all starts): z {best[0]:.2f} (k {best[1]}, start {best[2]}); shuffled {bc[0]:.2f}")
rows = []
for j in list(range(0, 8)) + [-1, -2, -3]:
    sel = [int(w[j]) for w in wall if len(w) > (j if j >= 0 else -j - 1)]
    rows.append((iocz(sel), j, len(sel)))
    for k in range(2, 12):
        for r in range(k):
            sel = [int(w[j]) for w in wall[r::k] if len(w) > (j if j >= 0 else -j - 1)]
            rows.append((iocz(sel), (j, k, r), len(sel)))
rows.sort(reverse=True, key=lambda t: t[0])
print(f"   j-th rune of every (k-th) word: largest z {rows[0][0]:.2f} {rows[0][1]} ({rows[0][2]} runes), second {rows[1][0]:.2f}; {len(rows)} selections")
