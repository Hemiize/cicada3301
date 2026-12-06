"""Shared helpers for the crib scripts: unsolved text structure, solved clauses, spellings,
key shapes and key-recognition tests."""
import sys, os, re, random
sys.path.insert(0, os.path.dirname(__file__))
import lp, solved, words2, bigdict
RI = lp.RUNE_IDX
N = 29
DICT = bigdict.DICT
ROOT = os.path.join(os.path.dirname(__file__), "..")


def parse_units(text):
    """Words of a section text with flags. Returns runes, words=[(a,b,clause_start,para_start)]."""
    runes, words = [], []
    cur = None
    cs, ps = True, True
    for ch in text:
        if ch in RI:
            if cur is None:
                cur = [len(runes), None, cs, ps]
                cs = ps = False
            runes.append(RI[ch])
        elif ch in "/\n%":
            continue
        else:
            if cur is not None:
                cur[1] = len(runes); words.append(tuple(cur)); cur = None
            if ch == ".":
                cs = True
            elif ch == "&":
                cs = ps = True
            elif ch.isalnum():
                cs = True          # a list number or literal starts a clause
    if cur is not None:
        cur[1] = len(runes); words.append(tuple(cur))
    return runes, words


def unsolved():
    out = {}
    for k in range(7, 16):
        if k == 10:
            continue
        out[k] = parse_units(solved.S[k])
    out[10] = parse_units(solved.S[10])
    return out


def solved_plain():
    """Plaintext indices of every solved section, reproduced from the raw runes."""
    res = {}
    for k, (name, fn) in solved.RECIPES.items():
        c = lp.idx(solved.S[k])
        spans = solved.word_spans(solved.S[k])
        if fn is None:
            sc, order, kk, p = solved.solve_section3(c, spans)
        else:
            skips = solved.find_skips(c, spans, solved.KEYFN[k]) if "unencrypted" in name else []
            p = fn(c, skips)
        res[k] = p
    return res


def solved_clauses():
    """List of clauses (list of rune-index words) of the solved plaintext, in book order."""
    pl = solved_plain()
    out = []
    for k in sorted(pl):
        p = pl[k]
        runes, words = parse_units(solved.S[k])
        cl = []
        for a, b, cs, ps in words:
            if cs and cl:
                out.append(cl); cl = []
            cl.append(tuple(p[a:b]))
        if cl:
            out.append(cl)
    return out


def to_letters(word):
    """Rune-spelled plaintext word -> letter-by-letter rune indices."""
    s = ""
    for i, x in enumerate(word):
        l = lp.LAT[x]
        if l == "NG" and not (i and lp.LAT[word[i - 1]] == "I"):
            l = "ING"
        if l == "IA":
            l = "IO"
        s += l
    return tuple(lp.LAT.index(ch) for ch in s)


def rune_word(w):
    w = w.upper().replace("V", "U").replace("K", "C").replace("QU", "CW").replace("Q", "C").replace("Z", "S")
    w = w.replace("ING", "NG").replace("IO", "IA")
    return tuple(lp.word_key(w))


def letter_word(w):
    return tuple(words2.plain_spell(w.upper()))


# ---------------- key shapes ----------------
def inv(x):
    return pow(x, N - 2, N)


def keys(c, prev, p):
    """c: cipher runes of the placement, prev: cipher rune before it (or None), p: plaintext.
    Returns dict shape -> key list (None where undefined)."""
    n = len(c)
    out = {"c-p": [(c[i] - p[i]) % N for i in range(n)],
           "p-c": [(p[i] - c[i]) % N for i in range(n)],
           "c+p": [(c[i] + p[i]) % N for i in range(n)]}
    st = [((c[i] - (c[i - 1] if i else prev)) % N) if (i or prev is not None) else None for i in range(n)]
    out["dc-p"] = [None if s is None else (s - p[i]) % N for i, s in enumerate(st)]
    out["p-dc"] = [None if s is None else (p[i] - s) % N for i, s in enumerate(st)]
    out["dc+p"] = [None if s is None else (s + p[i]) % N for i, s in enumerate(st)]
    out["(c+1)/(p+1)"] = [((c[i] + 1) * inv((p[i] + 1) % N)) % N if (p[i] + 1) % N else None for i in range(n)]
    out["(p+1)/(c+1)"] = [((p[i] + 1) * inv((c[i] + 1) % N)) % N if (c[i] + 1) % N else None for i in range(n)]
    return out


# ---------------- streams for recognition ----------------
def _streams(L=20100):
    pr = lp.primes(L + 50)
    def phi(n):
        r, m, q = n, n, 2
        while q * q <= m:
            if m % q == 0:
                while m % q == 0: m //= q
                r -= r // q
            q += 1
        if m > 1: r -= r // m
        return r
    fib = [0, 1]
    while len(fib) < L: fib.append((fib[-1] + fib[-2]) % N)
    S = {
        "primes": [p % N for p in pr[:L]],
        "primes-1": [(p - 1) % N for p in pr[:L]],
        "primes+1": [(p + 1) % N for p in pr[:L]],
        "n": [n % N for n in range(L)],
        "n^2": [n * n % N for n in range(L)],
        "tri": [n * (n + 1) // 2 % N for n in range(L)],
        "fib": fib[:L],
        "phi(n)": [phi(n) % N for n in range(1, L + 1)],
        "gaps": [(pr[i + 1] - pr[i]) % N for i in range(L)],
        "gemprime": [lp.PRIME[i % 29] % N for i in range(L)],
        "p^2": [p * p % N for p in pr[:L]],
        "cumprime": [],
    }
    t = 0
    for p in pr[:L]:
        t += p; S["cumprime"].append(t % N)
    for kw in ("DIUINITY", "FIRFUMFERENFE", "CIRCUMFERENCE", "INSTAR", "PRIMES", "TOTIENT", "CICADA",
               "PILGRIM", "WISDOM", "COAN", "PARABLE", "SACRED", "DIUINITY", "PRIMALITY", "CONSUMPTIAN",
               "PRESERUATIAN", "ADHERENCE", "LIBERPRIMUS", "WELCOME", "AWARNNG"):
        k = lp.word_key(kw)
        S["kw:" + kw] = [k[i % len(k)] for i in range(len(k) * 3)]
    return S


STREAMS = None
INDEX = None
K0 = 5


def build_index():
    """Shift-invariant index: tuple of K0 consecutive differences -> list of (stream, offset)."""
    global STREAMS, INDEX
    STREAMS = _streams()
    INDEX = {}
    for nm, s in STREAMS.items():
        d = [(s[i + 1] - s[i]) % N for i in range(len(s) - 1)]
        for o in range(len(d) - K0 + 1):
            INDEX.setdefault(tuple(d[o:o + K0]), []).append((nm, o))
    return INDEX


def stream_hits(k):
    """k: key list without None (contiguous). Exact shift-invariant match of all differences,
    either sign.  Needs at least K0+1 key values."""
    if len(k) < K0 + 1:
        return []
    hits = []
    for sg in (1, -1):
        kk = [(sg * x) % N for x in k]
        d = [(kk[i + 1] - kk[i]) % N for i in range(len(kk) - 1)]
        for nm, o in INDEX.get(tuple(d[:K0]), ()):
            s = STREAMS[nm]
            if o + len(kk) > len(s):
                continue
            if all((s[o + i + 1] - s[o + i]) % N == d[i] for i in range(len(d))):
                hits.append((nm, o, sg, (kk[0] - s[o]) % N))
    return hits


def low_complexity(k):
    """constant / arithmetic progression / constant second difference over the whole key."""
    if len(k) < 4:
        return None
    d1 = [(k[i + 1] - k[i]) % N for i in range(len(k) - 1)]
    if len(set(d1)) == 1:
        return "const" if d1[0] == 0 else "AP"
    if len(k) >= 5:
        d2 = [(d1[i + 1] - d1[i]) % N for i in range(len(d1) - 1)]
        if len(set(d2)) == 1:
            return "quad"
    for P in (2, 3):
        if len(k) >= 2 * P + 2 and all(k[i] == k[i + P] for i in range(len(k) - P)):
            return f"period{P}"
    return None


def english_key(k, lens):
    """Count crib words (len>=4) whose key segment is a dictionary word (running-key text test)."""
    hit, pos = 0, 0
    for L in lens:
        seg = k[pos:pos + L]
        if L >= 4 and None not in seg and tuple(seg) in DICT:
            hit += 1
        pos += L
    return hit


def echo_ok(c, p, lens, pos0=0):
    """Five-apart echo consistency inside words: cipher equal at j, j+5 <=> plain equal (same
    alphabet assumption).  Returns (constraints, violations)."""
    cons = viol = 0
    pos = 0
    for L in lens:
        for j in range(L - 5):
            a, b = pos + j, pos + j + 5
            ce = c[a] == c[b]; pe = p[a] == p[b]
            if ce or pe:
                cons += 1
                viol += ce != pe
        pos += L
    return cons, viol
