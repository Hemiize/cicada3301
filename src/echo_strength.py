import sys, os, collections
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np, lp, cumsum_key as CK
from words2 import text_words, rune_spell, plain_spell
import solved
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L)
CW = [tuple(c[first[k]:first[k] + L[k]]) for k in range(nw)]
def prof(words, d=5):
    h = np.zeros(5, int); dig = 0; n6 = 0; ex = collections.Counter()
    for x in words:
        if len(x) <= d: continue
        n6 += 1
        e = [i for i in range(len(x) - d) if x[i] == x[i + d]]
        h[min(len(e), 4)] += 1
        if any(b - a == 1 for a, b in zip(e, e[1:])): dig += 1; ex[tuple(x)] += 1
    return n6, h, dig, ex
def line(nm, words, spell=None, show=False):
    n6, h, dig, ex = prof(words)
    s = 815 / n6
    print(f"{nm}: {n6} words of 6+; per 815 such words: with 0/1/2/3/4+ five-apart pairs {np.round(h * s, 1).tolist()}; with two adjacent pairs (repeated digram five apart) {dig * s:.1f}")
    return ex
line("unread pages", CW)
res = solved.run(); txt = " ".join(t for k, (nm, sk, t, cov) in sorted(res.items()))
import re
sw = re.findall(r"[A-Z]+", txt.upper())
for nm, sp in (("letters", plain_spell), ("runes", rune_spell)):
    ok = []
    for x in sw:
        try: ok.append(tuple(sp(x)))
        except Exception: pass
    line(f"read pages, {nm}", ok)
for name, rel in (("Emerson", "data/texts/emerson_essays1.txt"), ("Mabinogion", "downloads/mabinogion/pg5160.txt"), ("Blake Marriage", "downloads/blake_marriage/pg45315.txt")):
    tw = text_words(os.path.join("C:/Claude/cicada3301", rel))
    for nm, sp in (("letters", plain_spell), ("runes", rune_spell)):
        ws = []
        for x in tw:
            try: ws.append(tuple(sp(x)))
            except Exception: pass
        ex = line(f"{name}, {nm} ({len(ws)} words)", ws)
        if name == "Emerson":
            print("    most frequent words with a repeated digram five apart:", ", ".join(f"{''.join(lp.LAT[v] for v in k)} {n}" for k, n in ex.most_common(14)))
# same for other distances in the unread text and Emerson letters: words with a repeated digram d apart
tw = text_words("C:/Claude/cicada3301/data/texts/emerson_essays1.txt"); EW = [tuple(plain_spell(x)) for x in tw]
print("repeated digram d apart inside a word (words per 2,896 words of text):")
for d in (2, 3, 4, 5, 6, 7, 8):
    def digs(words):
        return sum(1 for x in words if len(x) > d + 1 and any(x[i] == x[i + d] and x[i + 1] == x[i + d + 1] for i in range(len(x) - d - 1)))
    print(f"   d={d}: unread {digs(CW)}; Emerson letters {digs(EW) * 2896 / len(EW):.1f}")
