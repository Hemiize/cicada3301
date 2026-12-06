"""Word-level statistics of the unsolved text redone with the correct word segmentation
(words2.word_spans2: line ends and page marks do not break words)."""
import sys, os
import numpy as np
from collections import Counter
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
from words2 import word_spans2

N = 29
rng = np.random.default_rng(2)
secs = {k: np.array(lp.idx(S[k])) for k in range(7, 16)}
spans = {k: word_spans2(S[k]) for k in range(7, 16)}
solved_ks = [k for k in range(len(S)) if k not in range(7, 16)]
U = np.array([b - a for k in spans for a, b in spans[k]])
V = np.array([b - a for k in solved_ks for a, b in word_spans2(S[k])])
print(f"words: unsolved {len(U)} (mean {U.mean():.3f}), solved {len(V)} (mean {V.mean():.3f})")
for L in range(1, 15):
    print(f"  length {L:2d}: unsolved {100 * (U == L).mean():5.1f} %   solved {100 * (V == L).mean():5.1f} %")
print(f"  longest: unsolved {U.max()}, solved {V.max()}")

# doubles by place
ins = [0, 0]; brk = [0, 0]; posk = Counter(); ff = [0, 0]; ll = [0, 0]; fl = [0, 0]
for k in spans:
    c = secs[k]; sp = spans[k]
    for a, b in sp:
        for i in range(a + 1, b):
            ins[1] += 1
            if c[i] == c[i - 1]:
                ins[0] += 1
                posk["first pair" if i == a + 1 else ("last pair" if i == b - 1 else "middle")] += 1
    for (a, b), (a2, b2) in zip(sp, sp[1:]):
        if a2 == b:
            brk[1] += 1; brk[0] += int(c[b - 1] == c[a2])
        ff[1] += 1; ff[0] += int(c[a] == c[a2]); ll[1] += 1; ll[0] += int(c[b - 1] == c[b2 - 1]); fl[1] += 1; fl[0] += int(c[a] == c[b2 - 1])
print(f"doubles inside words {ins[0]}/{ins[1]} ({100 * ins[0] / ins[1]:.2f} %), across word breaks {brk[0]}/{brk[1]} ({100 * brk[0] / brk[1]:.2f} %); inside-word doubles by place: {dict(posk)}")
print(f"adjacent words: first=first {100 * ff[0] / ff[1]:.2f} %, last=last {100 * ll[0] / ll[1]:.2f} %, first=last of next {100 * fl[0] / fl[1]:.2f} %  (chance 3.45 %)")

# repeated words and word pairs
words = [(k, a, tuple(secs[k][a:b])) for k in spans for a, b in spans[k]]
cnt = Counter(w for _, _, w in words)
for Lmin in (3, 4, 5):
    rep = {w: n for w, n in cnt.items() if len(w) >= Lmin and n > 1}
    nw = sum(1 for _, _, w in words if len(w) >= Lmin)
    lens = Counter(len(w) for _, _, w in words if len(w) >= Lmin)
    exp = sum(n * (n - 1) / 2 / N ** L for L, n in lens.items())
    print(f"repeated words of {Lmin}+ runes: {len(rep)} (expected pairs by chance {exp:.2f}); " + ", ".join(lp.to_latin(list(w)) if hasattr(lp, 'to_latin') else str(w) for w in list(rep)[:12]))
pairs = Counter()
for (k, a, w), (k2, a2, w2) in zip(words, words[1:]):
    if k == k2:
        pairs[(w, w2)] += 1
print("repeated adjacent word pairs with total length >= 4:", [(w, w2, n) for (w, w2), n in pairs.items() if n > 1 and len(w) + len(w2) >= 4])

# per-word key: IoC of c[j2]-c[j1] inside words, from the start and from the end
def ioc(v):
    h = np.bincount(np.array(v) % N, minlength=N).astype(float); n = h.sum()
    return (h * (h - 1)).sum() / (n * (n - 1)) * N
res = []
for j1 in range(0, 4):
    for j2 in range(j1 + 1, 6):
        d_s = [w[j2] - w[j1] for _, _, w in words if len(w) > j2]
        d_e = [w[-1 - j1] - w[-1 - j2] for _, _, w in words if len(w) > j2]
        res.append((ioc(d_s), ioc(d_e), j1, j2, len(d_s)))
print("IoC of differences inside words (start-aligned / end-aligned):", ", ".join(f"{j1}-{j2}: {a:.2f}/{b:.2f} (n {n})" for a, b, j1, j2, n in res))
# IoC of the rune at word position j (start and end aligned)
print("IoC of runes by word position: start " + ", ".join(f"{ioc([w[j] for _,_,w in words if len(w) > j]):.3f}" for j in range(6)) + "; end " + ", ".join(f"{ioc([w[-1-j] for _,_,w in words if len(w) > j]):.3f}" for j in range(6)))
# one-rune words
one = Counter(w[0] for _, _, w in words if len(w) == 1)
print(f"one-rune words: {sum(one.values())}, IoC {ioc([w[0] for _,_,w in words if len(w) == 1]):.3f}, counts {sorted(one.values(), reverse=True)}")

# first clause of each section
for k in spans:
    txt = S[k]; out = []; pos = 0; cur = 0
    for ch in txt:
        if ch in lp.RUNE_IDX:
            cur += 1
        elif ch in "/\n%":
            continue
        else:
            if cur:
                out.append(cur); cur = 0
            if ch == ".":
                break
    print(f"sec {k}: first clause word lengths {out[:12]}")

# longest repeated run of word lengths
def longest_rep(L):
    best = 0; n = len(L)
    for o in range(1, n - 3):
        eq = (L[o:] == L[:-o]).astype(np.int8)
        # longest run of ones
        d = np.diff(np.concatenate([[0], eq, [0]])); st = np.nonzero(d == 1)[0]; en = np.nonzero(d == -1)[0]
        if len(st):
            best = max(best, int((en - st).max()))
    return best
print("longest repeated run of word lengths: unsolved", longest_rep(U), "shuffled", [longest_rep(rng.permutation(U)) for _ in range(4)])
