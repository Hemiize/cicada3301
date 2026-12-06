"""Mechanism track, follow-up 1: do the printed word breaks of sections 7-15 behave like plaintext
word breaks?  Sources (clauses = lists of word lengths): solved LP pages (rune spelling, and the
solved plaintext letter-spelled), Emerson (rune / letter spelling).  Transformations: identity,
fillers at word edges, fillers in every gap, breaks moved by one rune, word order shuffled inside
the clause, iid words (word list / salad), random re-segmentation of each clause with iid lengths
from the observed distribution.  Statistics per 2,896-word sample: length profile, r1, r2, clause
length in words, first word of a clause, last word before a full stop.
Usage: python -u -I mech_wordbreaks.py [trials]"""
import sys, os, re, random, math
sys.path.insert(0, os.path.dirname(__file__))
import lp, solved, words2

rng = random.Random(29)
RUNE = lp.RUNE_IDX
TRANSP = set("/\n%")
ROOT = os.path.join(os.path.dirname(__file__), "..")


def clauses_from_runes(text):
    """'-' ends a word, '.' and any other printed token end word and clause."""
    cl, cur, w = [], [], 0
    for ch in text:
        if ch in RUNE:
            w += 1
        elif ch in TRANSP:
            continue
        else:
            if w:
                cur.append(w); w = 0
            if ch != "-" and cur:
                cl.append(cur); cur = []
    if w:
        cur.append(w)
    if cur:
        cl.append(cur)
    return cl


def real():
    out = []
    for k in (7, 8, 9, 11, 12, 13, 14, 15):
        out += clauses_from_runes(solved.S[k])
    return out


def lp_solved_runes():
    out = []
    for k in (0, 1, 2, 3, 4, 5, 6, 16, 17):
        out += clauses_from_runes(solved.S[k])
    return out


def lp_solved_letters():
    raw = open(os.path.join(ROOT, "solved_plaintext.txt"), encoding="utf-8").read()
    raw = "\n".join(l for l in raw.splitlines() if not l.startswith("==="))
    out, cur = [], []
    for tok in re.findall(r"[A-Z]+|[0-9]+|[.|]", raw):
        if tok in ".|" or tok.isdigit():
            if cur:
                out.append(cur); cur = []
        else:
            cur.append(len(tok))     # Latin letters of the rune transliteration (TH = 2, NG = 2)
    if cur:
        out.append(cur)
    return out


def emerson(spelling):
    path = os.path.join(ROOT, "data", "texts", "emerson_essays1.txt")
    raw = open(path, encoding="utf-8", errors="ignore").read()
    raw = raw[raw.find("*** START"):raw.find("*** END")].upper()
    out, cur = [], []
    for tok in re.findall(r"[A-Z]+|[.!?]", raw)[30:]:
        if tok in ".!?":
            if cur:
                out.append(cur); cur = []
            continue
        try:
            n = len(words2.plain_spell(tok) if spelling == "letters" else words2.rune_spell(tok))
        except (ValueError, KeyError):
            continue
        if n:
            cur.append(n)
    return out


# ---------------- transformations (clause list -> clause list) ----------------

def t_identity(C):
    return [list(c) for c in C]


def t_edge_fill(C, q):
    """each word gets a filler rune at its start with prob q and at its end with prob q."""
    return [[L + (rng.random() < q) + (rng.random() < q) for L in c] for c in C]


def t_gap_fill(C, q):
    """every printed position a filler with prob q (independent): length L -> L + Binomial-ish."""
    out = []
    for c in C:
        nc = []
        for L in c:
            k = L + sum(rng.random() < q for _ in range(L))   # each real rune preceded by a filler w.p. q
            nc.append(k)
        out.append(nc)
    return out


def t_move(C, m):
    """each word break inside a clause moves one rune left or right with prob m (lengths stay >= 1)."""
    out = []
    for c in C:
        c = list(c)
        for i in range(len(c) - 1):
            if rng.random() < m:
                if rng.random() < 0.5 and c[i] > 1:
                    c[i] -= 1; c[i + 1] += 1
                elif c[i + 1] > 1:
                    c[i] += 1; c[i + 1] -= 1
        out.append(c)
    return out


def t_shuffle(C):
    out = []
    for c in C:
        c = list(c); rng.shuffle(c); out.append(c)
    return out


def t_iid(C):
    pool = [L for c in C for L in c]
    return [[rng.choice(pool) for _ in c] for c in C]


def t_reseg(C, dist):
    """keep the rune count of every clause, cut it into words with iid lengths drawn from dist;
    the last word takes what is left."""
    out = []
    for c in C:
        n = sum(c); nc = []
        while n > 0:
            L = rng.choice(dist)
            if L >= n:
                L = n
            nc.append(L); n -= L
        out.append(nc)
    return out


def t_reseg_redraw(C, dist):
    """as t_reseg but a too-long final draw is redrawn among lengths that fit (no truncation bias)."""
    out = []
    for c in C:
        n = sum(c); nc = []
        while n > 0:
            fits = [L for L in dist if L <= n]
            L = rng.choice(fits)
            nc.append(L); n -= L
        out.append(nc)
    return out


# ---------------- statistics ----------------

def corr(xs, ys):
    n = len(xs); mx = sum(xs) / n; my = sum(ys) / n
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs) / n); sy = math.sqrt(sum((y - my) ** 2 for y in ys) / n)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / n / (sx * sy)


def stats(C):
    W = [L for c in C for L in c]
    n = len(W)
    multi = [c for c in C if len(c) >= 2]
    first = [c[0] for c in multi]; last = [c[-1] for c in multi]
    cw = [len(c) for c in C]
    return dict(
        words=n, clauses=len(C), mean=sum(W) / n,
        s1=sum(1 for L in W if L == 1) / n, s2=sum(1 for L in W if L == 2) / n,
        s3=sum(1 for L in W if L == 3) / n, s7p=sum(1 for L in W if L >= 7) / n,
        r1=corr(W[:-1], W[1:]), r2=corr(W[:-2], W[2:]),
        r1in=corr([a for c in C for a in c[:-1]], [b for c in C for b in c[1:]]),
        cl_mean=sum(cw) / len(cw), cl_sd=math.sqrt(sum((x - sum(cw) / len(cw)) ** 2 for x in cw) / len(cw)),
        first_mean=sum(first) / len(first), first_le2=sum(1 for x in first if x <= 2) / len(first),
        last_mean=sum(last) / len(last), last_le2=sum(1 for x in last if x <= 2) / len(last),
    )


KEYS = ["mean", "s1", "s2", "s3", "s7p", "r1", "r2", "r1in", "cl_mean", "first_mean", "first_le2", "last_mean", "last_le2"]


def sample(C, nwords=2896):
    """contiguous run of clauses with about nwords words; if the source is short, clauses are
    drawn with replacement (block bootstrap with clause blocks)."""
    tot = sum(len(c) for c in C)
    out, got = [], 0
    if tot > nwords * 1.5:
        i = rng.randrange(0, len(C))
        while got < nwords:
            c = C[i % len(C)]; out.append(c); got += len(c); i += 1
    else:
        while got < nwords:
            c = rng.choice(C); out.append(c); got += len(c)
    return out


def main():
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    sys.stdout.reconfigure(encoding="utf-8")
    R = real()
    rs = stats(R)
    print("REAL  " + " ".join(f"{k}={rs[k]:.4g}" for k in ["words", "clauses"] + KEYS))
    dist = [L for c in R for L in c]
    sources = {"LPsolved-runes": lp_solved_runes(), "LPsolved-letters": lp_solved_letters(),
               "Emerson-runes": emerson("runes"), "Emerson-letters": emerson("letters")}
    T = {
        "identity": t_identity,
        "edge fill q=.06": lambda C: t_edge_fill(C, 0.06),
        "edge fill q=.10": lambda C: t_edge_fill(C, 0.10),
        "gap fill q=.10": lambda C: t_gap_fill(C, 0.10),
        "breaks moved m=.3": lambda C: t_move(C, 0.3),
        "breaks moved m=.6": lambda C: t_move(C, 0.6),
        "words shuffled in clause": t_shuffle,
        "iid words (list/salad)": t_iid,
        "reseg iid(real dist), trunc": lambda C: t_reseg(C, dist),
        "reseg iid(real dist), redraw": lambda C: t_reseg_redraw(C, dist),
    }
    for sname, C in sources.items():
        s0 = stats(C)
        print(f"\n=== source {sname}: {s0['words']} words, {s0['clauses']} clauses (whole source: "
              + " ".join(f"{k}={s0[k]:.3g}" for k in KEYS) + ")")
        for tname, fn in T.items():
            res = [stats(fn(sample(C))) for _ in range(trials)]
            parts, chi = [], 0.0
            for k in KEYS:
                xs = [r[k] for r in res]
                m = sum(xs) / len(xs); sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) or 1e-9
                z = (rs[k] - m) / sd; chi += z * z
                parts.append(f"{k}={m:.3g}({z:+.1f})")
            print(f"{tname:30s} sum z^2={chi:7.1f} | " + " ".join(parts))
            sys.stdout.flush()


if __name__ == "__main__":
    main()
