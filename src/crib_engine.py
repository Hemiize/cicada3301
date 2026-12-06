"""Systematic crib engine for sections 7-15.
Cribs: (A) LP title formulas and plausible titles, placed on whole clauses with the same word
lengths (rune spelling and letter-by-letter spelling); (B) every clause of the solved pages,
placed on clause starts whose first word lengths match (>= 3 words, or a whole clause of 2);
(C) LP vocabulary words of 6+ runes on every cipher word of the same length.
For each placement and 8 key shapes the implied key is judged by: exact shift-invariant match in
number / keyword streams (offsets 0-20,000), low complexity (constant, AP, quadratic, period 2-3),
English key words (running-key text), echo consistency.  Chance baseline: the same placements
with random dictionary cribs of the same word lengths.  Output: crib_engine.txt"""
import sys, os, random, time
from collections import Counter, defaultdict
sys.path.insert(0, os.path.dirname(__file__))
import crib_common as C
import lp, words2

OUT = open(os.path.join(C.ROOT, "crib_engine.txt"), "w", encoding="utf-8")


def P(*a):
    print(*a, file=OUT, flush=True)


t0 = time.time()
C.build_index()
P(f"stream index built: {len(C.STREAMS)} streams, {sum(len(v) for v in C.INDEX.values())} entries ({time.time() - t0:.0f}s)")
U = C.unsolved()

# random pools by length
pool_r = defaultdict(list)
for w in C.DICT:
    pool_r[len(w)].append(w)
pool_l = defaultdict(set)
for w in words2.text_words(os.path.join(C.ROOT, "data", "texts", "emerson_essays1.txt")):
    try:
        pool_l[len(words2.plain_spell(w))].add(tuple(words2.plain_spell(w)))
    except ValueError:
        pass
pool_l = {k: list(v) for k, v in pool_l.items()}
rng = random.Random(3301)

TITLES = ["A WARNING", "WELCOME", "WISDOM", "SOME WISDOM", "A KOAN", "THE LOSS OF DIVINITY", "AN INSTRUCTION",
          "AN END", "PARABLE", "KNOW THIS", "KNOW THESE", "CONSUMPTION", "PRESERVATION", "ADHERENCE",
          "A PARABLE", "A QUESTION", "THE TRUTH", "THE PRIMES ARE SACRED", "THE CIRCUMFERENCE", "THE INSTAR",
          "THE PILGRIMAGE", "THE DEEP WEB", "THE VOICE", "THE MASTER", "A LESSON", "THE PRIMES", "THE TOTIENT",
          "DIVINITY", "CIRCUMFERENCE", "INSTAR", "PILGRIM", "THE END", "THE GREAT JOURNEY", "AN INSTAR",
          "A WARNING TO", "SOME INSTRUCTION", "AN INSTRUCTION FOR", "A KOAN OF", "THE PRIMALITY", "PRIMALITY",
          "THE SACRED PRIMES", "THE PATH", "A MESSAGE", "THE MESSAGE", "THE CICADA", "CICADA", "A PILGRIMAGE",
          "THE LOSS OF CIRCUMFERENCE", "THE NATURE OF", "THE WAY", "A TRUTH", "SOME TRUTH", "AN END TO SELF"]
VOCAB = ["CIRCUMFERENCE", "DIVINITY", "PRIMES", "TOTIENT", "SACRED", "WISDOM", "PILGRIM", "INSTAR",
         "CONSUMPTION", "PRESERVATION", "ADHERENCE", "INSTRUCTION", "PILGRIMAGE", "ENLIGHTENED", "REALITY",
         "INTELLIGENCE", "CONSCIOUSNESS", "ENCRYPTED", "FUNCTION", "JOURNEY", "KNOWLEDGE", "DECEPTION",
         "EXPERIENCE", "MASTER", "STUDENT", "BEHAVIORS", "PRACTICES", "NUMBERS", "WITHIN", "THINGS", "PRIMALITY",
         "EMERGE", "SURFACE", "TUNNELLING", "PARABLE", "WARNING", "MESSAGE", "DIVINE", "TRUTH", "OURSELVES"]


def spell(phrase, mode):
    f = C.rune_word if mode == "rune" else C.letter_word
    return [f(w) for w in phrase.split()]


def judge(c, prev, p, lens, sec, pos):
    """Return list of (test, shape, detail) hits."""
    hits = []
    ks = C.keys(c, prev, p)
    for shape, k in ks.items():
        kk = k[1:] if k and k[0] is None else k
        if None in kk:
            continue
        for h in C.stream_hits(kk):
            hits.append(("stream", shape, h))
        lc = C.low_complexity(kk)
        if lc:
            hits.append(("lowcx", shape, lc))
        e = C.english_key(k, lens)
        if e:
            hits.append(("engkey", shape, e))
    return hits


def placements_clause(clen, whole, minw):
    """Yield (sec, wordindex) where the clause starting there matches length list clen."""
    m = len(clen)
    for sec, (runes, words) in U.items():
        for wi, (a, b, cs, ps) in enumerate(words):
            if not cs:
                continue
            seg = words[wi:wi + m]
            if len(seg) < m or [y - x for x, y, _, _ in seg] != list(clen):
                continue
            if any(s[2] for s in seg[1:]):
                continue                     # crib must not cross a clause end
            nxt = words[wi + m] if wi + m < len(words) else None
            clause_ends = nxt is None or nxt[2]
            if whole and not clause_ends:
                continue
            if not whole and m < minw and not clause_ends:
                continue
            yield sec, wi, ps


def run_crib(label, words_p, sec, wi, R, pools, results, tag):
    runes, words = U[sec]
    m = len(words_p)
    a = words[wi][0]; b = words[wi + m - 1][1]
    c = runes[a:b]
    prev = runes[a - 1] if a else None
    p = [x for w in words_p for x in w]
    lens = [len(w) for w in words_p]
    h = judge(c, prev, p, lens, sec, a)
    cons, viol = C.echo_ok(c, p, lens)
    results["real"].append((label, tag, sec, a, h, cons, viol, len(p)))
    for _ in range(R):
        rp = [rng.choice(pools[L]) for L in lens]
        rr = [x for w in rp for x in w]
        hr = judge(c, prev, rr, lens, sec, a)
        cr, vr = C.echo_ok(c, rr, lens)
        results["rand"].append((tag, hr, cr, vr, len(rr)))


results = {"real": [], "rand": []}
n_place = Counter()
# (A) titles on whole clauses
for mode in ("rune", "letter"):
    pools = pool_r if mode == "rune" else pool_l
    for t in TITLES:
        try:
            wp = spell(t, mode)
        except ValueError:
            continue
        for sec, wi, ps in placements_clause([len(w) for w in wp], True, 1):
            run_crib(f"{t} [{mode}]", wp, sec, wi, 200, pools, results, "A")
            n_place["A"] += 1
P(f"(A) title placements: {n_place['A']} ({time.time() - t0:.0f}s)")

# (B) solved clauses
SC = C.solved_clauses()
seen = set()
for mode in ("rune", "letter"):
    pools = pool_r if mode == "rune" else pool_l
    for cl in SC:
        wp = [w if mode == "rune" else C.to_letters(w) for w in cl if w]
        key = (mode, tuple(wp))
        if key in seen or len(wp) < 2:
            continue
        seen.add(key)
        label = " ".join(lp.to_latin(w) for w in cl)
        for sec, wi, ps in placements_clause([len(w) for w in wp], False, 3):
            run_crib(f"{label} [{mode}]", wp, sec, wi, 50, pools, results, "B")
            n_place["B"] += 1
P(f"(B) solved-clause placements: {n_place['B']} from {len(seen)} distinct clauses ({time.time() - t0:.0f}s)")

# (C) vocabulary words on every cipher word of the same length
for mode in ("rune", "letter"):
    pools = pool_r if mode == "rune" else pool_l
    for v in VOCAB:
        try:
            wp = spell(v, mode)
        except ValueError:
            continue
        L = len(wp[0])
        if L < 6:
            continue
        for sec, (runes, words) in U.items():
            for wi, (a, b, cs, ps) in enumerate(words):
                if b - a == L:
                    run_crib(f"{v} [{mode}]", wp, sec, wi, 10, pools, results, "C")
                    n_place["C"] += 1
P(f"(C) vocabulary placements: {n_place['C']} ({time.time() - t0:.0f}s)")

# ---- summary vs chance
P("\n== hits vs chance (expected = random-crib hits scaled to the number of real placements)")
for tag, R in (("A", 200), ("B", 50), ("C", 10)):
    real = [r for r in results["real"] if r[1] == tag]
    rand = [r for r in results["rand"] if r[0] == tag]
    for test in ("stream", "lowcx", "engkey"):
        nr = sum(1 for r in real for h in r[4] if h[0] == test)
        nn = sum(1 for r in rand for h in r[1] if h[0] == test) / R
        pr = sum(1 for r in real if any(h[0] == test for h in r[4]))
        pn = sum(1 for r in rand if any(h[0] == test for h in r[1])) / R
        P(f" set {tag} test {test:7s}: hits {nr:5d} expected {nn:8.2f} | placements with a hit {pr} expected {pn:.2f}")
    cons = sum(r[5] for r in real); viol = sum(r[6] for r in real)
    rc = sum(r[2] for r in rand) / R; rv = sum(r[3] for r in rand) / R
    P(f" set {tag} echo: real constraints {cons} violations {viol} | random cribs constraints {rc:.1f} violations {rv:.1f}")

P("\n== every real hit (stream and low-complexity), and engkey hits with >=2 words")
for label, tag, sec, a, h, cons, viol, n in results["real"]:
    for hh in h:
        if hh[0] in ("stream", "lowcx") or (hh[0] == "engkey" and hh[2] >= 2):
            P(f"  [{tag}] sec {sec} rune {a} len {n} {label}: {hh}")

P("\n== title placements (set A), for the record")
for label, tag, sec, a, h, cons, viol, n in results["real"]:
    if tag == "A":
        P(f"  sec {sec} rune {a}: {label}; echo {cons}/{viol}; hits {len(h)}")
P(f"done {time.time() - t0:.0f}s")
OUT.close()
