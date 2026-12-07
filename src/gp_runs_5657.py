"""Outside claim (r/cicada, user 7he5haman): in the read text of pages 56-57 a run of 75 runes
(IS THE DUTY ... THIS PAGE. PARABLE. LIKE THE INSTAR ... SURFACE., the unenciphered F left out)
has Gematria prime sum 3301, and the next 31 runes (WE MUST SHED OUR OWN CIRCUMFERENCES + the F
of FIND) have sum 1033.  (1) Recount.  (2) How often does chance give two neighbouring runs of
whole words with sums from {3301, 1033} when the same freedoms are allowed: a run may drop the
unenciphered F runes inside it, and may take the first rune of the next word if it is F?
Null: the same words in shuffled order (5,000 shuffles), for the two pages and for all read pages."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, solved
PR = np.array(lp.PRIME); rng = np.random.default_rng(3)


def plain(k):
    c = lp.idx(solved.S[k]); spans = solved.word_spans(solved.S[k]); name, fn = solved.RECIPES[k]; skips = []
    if fn is None: sc, order, kk, p = solved.solve_section3(c, spans)
    else:
        if "unencrypted" in name: skips = solved.find_skips(c, spans, solved.KEYFN[k])
        p = fn(c, skips)
    p = np.asarray(p); words = []
    for a, b in spans:
        if b - a > 20: continue           # the number block
        words.append((p[a:b], np.array([q in set(skips) for q in range(a, b)])))
    return words


w56, w57 = plain(16), plain(17)
txt = lambda ws: " ".join("".join(lp.LAT[x] for x in a) for a, _ in ws)
print("56:", txt(w56)); print("57:", txt(w57))
allw = w56 + w57
names = ["".join(lp.LAT[x] for x in a) for a, _ in allw]
i0 = names.index("IS"); i1 = names.index("SURFACE"); i2 = names.index("CIRCUMFERENCES")
A = allw[i0:i1 + 1]; B = allw[i1 + 1:i2 + 1]
sA = sum(PR[a].sum() for a, _ in A); nA = sum(len(a) for a, _ in A); skA = sum(PR[a][s].sum() for a, s in A); nsk = sum(s.sum() for _, s in A)
sB = sum(PR[a].sum() for a, _ in B); nB = sum(len(a) for a, _ in B); nxt = allw[i2 + 1][0][0]
print(f"(1) run A: {nA} runes, prime sum {sA}; unenciphered F inside: {nsk} (sum {skA}); without them {nA - nsk} runes, sum {sA - skA}")
print(f"    run B: {nB} runes, prime sum {sB}; next rune {lp.LAT[nxt]} ({PR[nxt]}); with it {nB + 1} runes, sum {sB + PR[nxt]}")
h = [sum(len(a) for a, _ in allw[i0:names.index('PAGE', i0) + 1]) - nsk, sum(len(a) for a, _ in allw[names.index('PARABLE'):i1 + 1])]
print(f"    halves of run A: {h}")
TARGET = {3301, 1033}


def count(ws):
    """number of places b where a run of whole words ending before b and a run starting at b both
    hit a target, with the allowed freedoms."""
    m = len(ws); s = np.array([PR[a].sum() for a, _ in ws]); sk = np.array([PR[a][f].sum() for a, f in ws]); f0 = np.array([a[0] == 0 for a, _ in ws])
    cs = np.r_[0, np.cumsum(s)]; ck = np.r_[0, np.cumsum(sk)]; hits = 0; single = 0
    endsA = np.zeros(m + 1, bool); startsB = np.zeros(m + 1, bool)
    for a in range(m):
        for b in range(a + 1, m + 1):
            tot = cs[b] - cs[a]
            if tot > 3301 + 400: break
            v = {tot, tot - (ck[b] - ck[a])}
            if b < m and f0[b]: v |= {x + 2 for x in v}
            if v & TARGET: endsA[b] = True; startsB[a] = True; single += 1
    return int((endsA & startsB).sum()), single


for nm, ws in (("pages 56-57", allw), ("all read pages", sum((plain(k) for k in solved.RECIPES), []))):
    real = count(ws); nul = []
    for _ in range(5000 if len(ws) < 100 else 600):
        p = rng.permutation(len(ws)); nul.append(count([ws[q] for q in p]))
    nul = np.array(nul)
    print(f"(2) {nm}: {len(ws)} words; runs hitting 3301 or 1033: {real[1]} (shuffled order {nul[:, 1].mean():.1f} +- {nul[:, 1].std():.1f}); word breaks where one such run ends and another starts: {real[0]} (shuffled {nul[:, 0].mean():.2f}; share of shuffles with at least {max(real[0], 1)}: {np.mean(nul[:, 0] >= max(real[0], 1)):.3f})")
