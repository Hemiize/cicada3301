"""In-word match rate at lags 2..7 conditional on: own word length, previous word length,
next word length, the word's number in its clause, what ends the word."""
import sys, os, re
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
from words2 import word_spans2
P = 1 / 29
words = []   # (section, idx-in-section, runes, prev len, next len)
for k in range(7, 16):
    c = np.array(lp.idx(S[k])); sp = word_spans2(S[k])
    L = [b - a for a, b in sp]
    for n, (a, b) in enumerate(sp):
        words.append(dict(sec=k, n=n, r=c[a:b], L=b - a, prev=L[n - 1] if n else 0, nxt=L[n + 1] if n + 1 < len(L) else 0))
def rate(ws, g):
    m = n = 0
    for w in ws:
        r = w["r"]
        if len(r) > g:
            m += int((r[:-g] == r[g:]).sum()); n += len(r) - g
    return m, n
def show(label, ws, lags=(3, 4, 5, 6, 7)):
    out = f"  {label:28s}"
    for g in lags:
        m, n = rate(ws, g)
        if n < 60: out += "        -        "; continue
        out += f"  {100 * m / n:5.2f} ({(m - n * P) / np.sqrt(n * P * (1 - P)):+4.1f},{n:5d})"
    print(out)
print("rate % (z, pairs) at lags 3 4 5 6 7")
print("own word length:")
for L in range(6, 15):
    show(f"length {L}", [w for w in words if w["L"] == L])
print("previous word length:")
for L in range(0, 11):
    show(f"prev {L}", [w for w in words if w["prev"] == L])
show("prev >= 11", [w for w in words if w["prev"] >= 11])
print("next word length:")
for L in range(0, 11):
    show(f"next {L}", [w for w in words if w["nxt"] == L])
print("word number in section mod m (lag 5 only):")
for m in (2, 3, 4, 5, 6, 7):
    print("  mod", m, " ".join(f"{100 * rate([w for w in words if w['n'] % m == r], 5)[0] / max(1, rate([w for w in words if w['n'] % m == r], 5)[1]):5.2f}" for r in range(m)))
print("lag 5, by place j of the first rune (from start) and by distance of the second rune from the word end:")
for j in range(0, 8):
    m = n = 0
    for w in words:
        r = w["r"]
        if len(r) > j + 5:
            n += 1; m += int(r[j] == r[j + 5])
    print(f"  j = {j}: {m:3d} / {n:4d}  {100 * m / max(n, 1):5.2f} %")
for e in range(0, 8):
    m = n = 0
    for w in words:
        r = w["r"]
        if len(r) > e + 5:
            n += 1; m += int(r[-1 - e] == r[-6 - e])
    print(f"  from end {e}: {m:3d} / {n:4d}  {100 * m / max(n, 1):5.2f} %")
