"""Exhaustive enumeration for the strongest hot stretch (section 14, text words 1,940-1,955).
Model: every place of a word (counted from the start) has one substitution alphabet, the same for
all even-sum words of the stretch; plaintext is English spelled letter by letter.  The linked
words are  I-R, I-R-G, I-R-G-T-EA, I-AE-L-M, I-AE-L-S-NG-J-J-IA, IA-H-L-T-W-X-EO, L-R, L-EO-Y-T,
T-AE-U.  All assignments of dictionary words that are consistent (equal cipher runes at a place
= equal letters, different runes = different letters) are enumerated and ranked by the sum of
log word frequencies.  Reported: how many complete readings exist (the fewer, the more a reading
means), the best ones, and whether each also obeys the five-cycle (place j + 5 = place j).
Usage: seg14_enumerate.py [vocabulary size, default 20000]"""
import sys, os, math
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from words2 import plain_spell
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NV = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
R = lambda s: tuple(lp.LAT.index(x) for x in s.split("-"))
CW = [R("I-R-G-T-EA"), R("I-R-G"), R("I-R"), R("I-AE-L-M"), R("I-AE-L-S-NG-J-J-IA"), R("IA-H-L-T-W-X-EO"), R("L-R"), R("L-EO-Y-T"), R("T-AE-U")]
vocab = {}; freq = {}
tot = 0
with open(os.path.join(ROOT, "downloads", "wordfreq", "count_1w.txt"), encoding="utf-8") as f:
    for i, line in enumerate(f):
        if i >= NV: break
        wd, n = line.split()
        if not wd.isalpha(): continue
        try: x = tuple(plain_spell(wd.upper()))
        except Exception: continue
        if len(x) == 1 and wd not in ("a", "i", "o"): continue
        if len(x) == 2 and wd not in ("of", "to", "in", "is", "it", "be", "as", "at", "so", "we", "he", "by", "or", "on", "do", "if", "me", "my", "up", "an", "go", "no", "us", "am"): continue
        if x not in freq: freq[x] = (int(n), wd.upper())
        else: freq[x] = (freq[x][0] + int(n), freq[x][1])
T = sum(v[0] for v in freq.values())
byL = {}
for x, (n, wd) in freq.items(): byL.setdefault(len(x), []).append((math.log(n / T), x, wd))
for L in byL: byL[L].sort(reverse=True)
print(f"vocabulary: {len(freq)} spellings from the {NV} most frequent words")


def consistent(maps, inv, cw, pw, mod5):
    new = []
    for j, (cr, pl) in enumerate(zip(cw, pw)):
        p = j % 5 if mod5 else j
        if maps[p].get(cr, pl) != pl or inv[p].get(pl, cr) != cr:
            for pp, a, b in new: del maps[pp][a]; del inv[pp][b]
            return None
        if cr not in maps[p]: maps[p][cr] = pl; inv[p][pl] = cr; new.append((p, cr, pl))
    return new


def search(mod5, limit=2000000):
    sols = []; maps = [dict() for _ in range(8)]; inv = [dict() for _ in range(8)]; count = [0]

    def rec(i, score, words):
        if i == len(CW):
            count[0] += 1; sols.append((score, tuple(words)))
            if len(sols) > 4000: sols.sort(reverse=True); del sols[2000:]
            return
        cw = CW[i]
        for lg, x, wd in byL.get(len(cw), []):
            new = consistent(maps, inv, cw, x, mod5)
            if new is None: continue
            rec(i + 1, score + lg, words + [wd])
            for pp, a, b in new: del maps[pp][a]; del inv[pp][b]
            if count[0] > limit: return
    rec(0, 0.0, [])
    sols.sort(reverse=True)
    return count[0], sols


for mod5 in (False, True):
    n, sols = search(mod5)
    print(f"\n{'five-cycle (place j + 5 uses the alphabet of place j)' if mod5 else 'one alphabet per exact place'}: {n} complete consistent readings")
    for s, ws in sols[:40]:
        print(f"   {s:7.1f}  " + "  ".join(ws))
    # first three words only: how many prefix triples exist at all
    if not mod5:
        trip = {}
        for s, ws in sols: trip.setdefault(ws[:3], 0); trip[ws[:3]] += 1
        print(f"   distinct readings of I-R-G-T-EA / I-R-G / I-R among the best {len(sols)}: {len(trip)}: " + "; ".join(" ".join(k) for k in list(trip)[:40]))
