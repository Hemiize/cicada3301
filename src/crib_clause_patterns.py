"""Word-length patterns of whole clauses: which unsolved clauses have exactly the word-length
vector of a clause on the solved pages (rune and letter spelling) or of an Emerson sentence?
Baselines: the same counts with the unsolved words shuffled inside the text (clause sizes kept).
Output: crib_clause_patterns.txt"""
import sys, os, re, random
from collections import Counter
sys.path.insert(0, os.path.dirname(__file__))
import crib_common as C
import lp, words2

OUT = open(os.path.join(C.ROOT, "crib_clause_patterns.txt"), "w", encoding="utf-8")


def P(*a):
    print(*a, file=OUT, flush=True)


U = C.unsolved()
clauses = []   # (sec, start rune, [lens])
for sec, (runes, words) in U.items():
    cur = None
    for a, b, cs, ps in words:
        if cs:
            if cur: clauses.append(cur)
            cur = (sec, a, [])
        cur[2].append(b - a)
    if cur: clauses.append(cur)
P(f"unsolved clauses: {len(clauses)}; with >=3 words: {sum(len(c[2]) >= 3 for c in clauses)}")

SC = C.solved_clauses()
ref_r = Counter(tuple(len(w) for w in cl) for cl in SC)
ref_l = Counter(tuple(len(C.to_letters(w)) for w in cl) for cl in SC)
# Emerson sentences
raw = open(os.path.join(C.ROOT, "data", "texts", "emerson_essays1.txt"), encoding="utf-8", errors="ignore").read()
s, e = raw.find("*** START"), raw.find("*** END")
sents = re.split(r"[.;:!?]", raw[s:e].upper())
em_r, em_l = Counter(), Counter()
for st in sents:
    ws = re.findall(r"[A-Z]+", st)
    if not ws:
        continue
    try:
        em_r[tuple(len(C.rune_word(w)) for w in ws)] += 1
        em_l[tuple(len(C.letter_word(w)) for w in ws)] += 1
    except ValueError:
        pass
P(f"reference: {len(SC)} solved clauses, {sum(em_r.values())} Emerson sentences/clauses")


def count(cls, ref, minw):
    hits = [c for c in cls if len(c[2]) >= minw and tuple(c[2]) in ref]
    return hits


rng = random.Random(1)
allw = [L for c in clauses for L in c[2]]
for name, ref in (("solved rune", ref_r), ("solved letter", ref_l), ("Emerson rune", em_r), ("Emerson letter", em_l)):
    for minw in (2, 3, 4, 5):
        real = count(clauses, ref, minw)
        null = []
        for t in range(200):
            sh = allw[:]; rng.shuffle(sh)
            it = iter(sh)
            cl2 = [(0, 0, [next(it) for _ in c[2]]) for c in clauses]
            null.append(len(count(cl2, ref, minw)))
        m = sum(null) / len(null); sd = (sum((x - m) ** 2 for x in null) / len(null)) ** .5
        P(f" {name:15s} min words {minw}: real {len(real):3d}  shuffled {m:6.2f} +- {sd:4.2f}  (z {(len(real) - m) / (sd or 1):+.1f}, max of 200 {max(null)})")
    P("   matches with >= 3 words: " + "; ".join(f"s{c[0]}@{c[1]} {c[2]}" for c in count(clauses, ref, 3))[:1500])

P("\nSolved clauses that the matches correspond to (solved reference, >=3 words):")
inv_r, inv_l = {}, {}
for cl in SC:
    inv_r.setdefault(tuple(len(w) for w in cl), []).append(" ".join(lp.to_latin(w) for w in cl))
    inv_l.setdefault(tuple(len(C.to_letters(w)) for w in cl), []).append(" ".join(lp.to_latin(w) for w in cl))
for c in clauses:
    if len(c[2]) >= 3:
        for nm, iv in (("rune", inv_r), ("letter", inv_l)):
            if tuple(c[2]) in iv:
                P(f"  s{c[0]}@{c[1]} {c[2]} [{nm}] = {iv[tuple(c[2])][:3]}")
OUT.close()
