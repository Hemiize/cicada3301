"""Per-page prefix attack: decrypt only the words before the first ᚠ on each page
(where an 'F is not encrypted' skip cannot yet have shifted the key) and score
dictionary hits. Same mechanism as 'An End', any stream, any offset."""
import sys, os
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import CANON, word_spans, S
from attacks import STREAMS

# control: the solved 'An End' page must be found by this method
pages = []
for k in list(range(7, 16)) + [16, 1, 5]:
    for j, pg in enumerate(S[k].split("%")):
        if lp.idx(pg):
            pages.append((k, j, pg))

KEYWORDS = ["DIUINITY", "FIRFUMFERENFE", "CIRCUMFERENCE", "INSTAR", "PRIMALITY", "CICADA",
            "PILGRIM", "WISDOM", "PARABLE", "PRIMES", "TOTIENT", "SACRED", "COAN", "WELCOME",
            "EMERGE", "SHADOWS", "BUFFERS", "OBSCURA", "MOBIUS", "ANALOG", "CABAL", "AETHEREAL",
            "UOID", "CARNAL", "MOURNFUL", "FORM", "LIBERPRIMUS", "PRIMUS", "SELF", "TRUTH", "I"]
for w in KEYWORDS:
    kk = lp.word_key(w)
    STREAMS["kw " + w] = (kk * 2000)[:4400]


def prefix(c, spans, limit=40):
    """word spans fully before the first F rune (max `limit` runes)."""
    first_f = next((i for i, x in enumerate(c) if x == 0), len(c))
    end = min(first_f, limit)
    return [(a, b) for a, b in spans if b <= end], end


def hits(p, spans):
    h = 0
    for a, b in spans:
        w = lp.to_latin(p[a:b]).replace("ING", "NG")
        if b - a >= 2 and w in CANON:
            h += b - a
    return h


results = []
for k, j, pg in pages:
    c = lp.idx(pg); spans = word_spans(pg)
    ps, end = prefix(c, spans)
    tot = sum(b - a for a, b in ps)
    if tot < 6:
        continue
    best = (0, "")
    for name, st in STREAMS.items():
        offs = range(0, 400) if not name.startswith("kw") else range(len(lp.word_key(name[3:])))
        for off in offs:
            key = st[off:off + end]
            for sign in (1, -1):
                for atb in (0, 1):
                    x = lp.atbash(c[:end]) if atb else c[:end]
                    p = [(a + sign * kv) % 29 for a, kv in zip(x, key)]
                    h = hits(p, ps)
                    if h > best[0]:
                        best = (h, f"{name} off={off} sign={sign:+d} atb={atb} -> {' '.join(lp.to_latin(p[a:b]) for a, b in ps)}")
    results.append((k, j, tot, best))
    print(f"sec {k:2d} page {j}: prefix {tot:2d} runes in words, best hit {best[0]:2d} ({best[0]/tot:.0%})  {best[1]}")
    sys.stdout.flush()
