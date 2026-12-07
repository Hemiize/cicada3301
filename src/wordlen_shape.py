"""What kind of object is the word-length sequence of sections 7-15?
1. length histogram: unsolved / solved pages / Emerson (rune spelling); chi-square between them.
2. lag-1 correlation using only pairs of words that both lie wholly inside one printed line
   (no dependence on how words wrap over line ends).
3. clause lengths in words: real sentences are not geometric; stops strewn at random are.
4. per section: lag-1 correlation and pair chi-square.
5. first word of a clause / of a titled segment: share of short words."""
import sys, os, re
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from solved import S
from words2 import word_spans2, rune_spell
rng = np.random.default_rng(3)
UN = list(range(7, 16)); SO = [0, 1, 2, 3, 4, 5, 6, 16, 17]


def clauses(secs):
    out = []
    for k in secs:
        t = S[k]; spans = word_spans2(t); r = 0; ends = set()
        for ch in t:
            if ch in lp.RUNE_IDX:
                r += 1
            elif ch == ".":
                ends.add(r)
        cur = []
        for a, b in spans:
            cur.append(b - a)
            if b in ends:
                out.append(cur); cur = []
        if cur:
            out.append(cur)
    return out


def emerson():
    here = os.path.dirname(os.path.abspath(__file__))
    raw = open(os.path.join(here, "..", "data", "texts", "emerson_essays1.txt"), encoding="utf-8", errors="replace").read()
    out = []
    for sent in re.split(r"[.!?]+", raw):
        ws = []
        for w in re.findall(r"[A-Za-z]+", sent):
            try:
                ws.append(len(rune_spell(w.upper())))
            except Exception:
                pass
        if ws:
            out.append(ws)
    return out


def hist(c, top=13):
    a = np.array([min(x, top) for cl in c for x in cl]); return np.bincount(a, minlength=top + 1)[1:]


def corr1(c):
    allw = np.array([x for cl in c for x in cl], float); mu = allw.mean(); var = allw.var()
    x = np.array([cl[i] for cl in c for i in range(len(cl) - 1)], float); y = np.array([cl[i + 1] for cl in c for i in range(len(cl) - 1)], float)
    return ((x - mu) * (y - mu)).mean() / var, 1 / np.sqrt(len(x)), len(x)


cu = clauses(UN); cs = clauses(SO); ce = emerson()
hu = hist(cu); hs = hist(cs); he = hist(ce)
print("1. word-length histogram, per cent (1..12, 13+)")
for nm, h in (("unsolved", hu), ("solved pages", hs), ("Emerson", he)):
    print(f"   {nm:13s} n {h.sum():6d} mean {sum((i + 1) * v for i, v in enumerate(h)) / h.sum():.2f}  " + " ".join(f"{100 * v / h.sum():5.1f}" for v in h))


def chi(h, ref):
    e = ref / ref.sum() * h.sum(); m = e > 0
    return float((((h - e) ** 2 / e)[m]).sum()), int(m.sum() - 1)


print(f"   chi-square unsolved against the solved-page shape: {chi(hu, hs)[0]:.0f} on {chi(hu, hs)[1]}; against Emerson: {chi(hu, he)[0]:.0f} on {chi(hu, he)[1]}; solved against Emerson: {chi(hs, he)[0]:.0f} on {chi(hs, he)[1]}")
# geometric / Poisson reference with the same mean
mu = sum((i + 1) * v for i, v in enumerate(hu)) / hu.sum()
from math import exp, factorial
po = np.array([exp(-(mu - 1)) * (mu - 1) ** i / factorial(i) for i in range(13)]); po[-1] += 1 - po.sum()
print(f"   chi-square unsolved against 1 + Poisson({mu - 1:.2f}): {chi(hu, po)[0]:.0f} on 12")

print("2. lag-1 correlation of word lengths, only pairs of words lying wholly inside one printed line")
for nm, secs in (("unsolved", UN), ("solved pages", SO)):
    xs = []; ys = []; allw = []
    for k in secs:
        t = S[k]; spans = word_spans2(t); r = 0; line = 0; line_of = {}
        starts = {}
        for ch in t:
            if ch in lp.RUNE_IDX:
                line_of[r] = line; r += 1
            elif ch == "/":
                line += 1
        allw += [b - a for a, b in spans]
        for (a, b), (a2, b2) in zip(spans, spans[1:]):
            if line_of[a] == line_of[b - 1] == line_of[a2] == line_of[b2 - 1]:
                xs.append(b - a); ys.append(b2 - a2)
    allw = np.array(allw, float); x = np.array(xs, float); y = np.array(ys, float)
    print(f"   {nm:13s} {len(x)} pairs: correlation {np.corrcoef(x, y)[0, 1]:+.3f} +- {1 / np.sqrt(len(x)):.3f}")

print("3. clause lengths in words")
for nm, c in (("unsolved", cu), ("solved pages", cs), ("Emerson", ce)):
    L = np.array([len(x) for x in c]); p = 1 / L.mean()
    geo = [(1 - p) ** (a - 1) - (1 - p) ** b for a, b in ((1, 3), (4, 8), (9, 16), (17, 30), (31, 10 ** 6))]
    obs = [((L >= a) & (L <= b)).mean() for a, b in ((1, 3), (4, 8), (9, 16), (17, 30), (31, 10 ** 6))]
    print(f"   {nm:13s} {len(L)} clauses, mean {L.mean():.1f}, sd {L.std():.1f} (geometric would have sd {np.sqrt(1 - p) / p:.1f}); shares 1-3 / 4-8 / 9-16 / 17-30 / 31+: " + " ".join(f"{o:.2f}" for o in obs) + "   geometric: " + " ".join(f"{g:.2f}" for g in geo))

print("4. per section: lag-1 correlation inside clauses")
for k in UN:
    c = clauses([k]); r, e, n = corr1(c)
    if n > 20:
        print(f"   section {k:2d}: {r:+.3f} +- {e:.3f} ({n} pairs)")
r, e, n = corr1(cs); print(f"   solved pages: {r:+.3f} +- {e:.3f}")
for k in SO:
    c = clauses([k]); r, e, n = corr1(c)
    if n > 20:
        print(f"   solved section {k:2d}: {r:+.3f} +- {e:.3f} ({n} pairs)")

print("5. first word of a clause: share with at most 3 runes (all words: unsolved %.3f, solved %.3f, Emerson %.3f)" % tuple(np.mean([x <= 3 for cl in c for x in cl]) for c in (cu, cs, ce)))
for nm, c in (("unsolved", cu), ("solved pages", cs), ("Emerson", ce)):
    f = np.array([cl[0] for cl in c]); l = np.array([cl[-1] for cl in c])
    print(f"   {nm:13s} first word <= 3: {np.mean(f <= 3):.3f}; last word <= 3: {np.mean(l <= 3):.3f}; second word <= 3: {np.mean([cl[1] <= 3 for cl in c if len(cl) > 1]):.3f}")
