"""Word drag: a test that does not care in which order the words stand.
If the unread pages are natural text whose WORDS were put in another order after (or before)
enciphering with a running key, every aligned key test fails, because each word sits at an
unknown place of the key.  But each word still equals 'plain word +- key piece'.  So: slide every
long cipher word (8 runes or more) along a candidate key stream at EVERY offset and look the
result up in an English dictionary.  A long random string is almost never a word, so the right
stream shows as hundreds of words with a hit, a wrong one as two or three.
The lookup uses the differences between neighbouring runes of a word, so a constant added to
every rune (any Caesar shift on top) does not matter.  Four shapes per stream:
   p = c - k + t,  p = c + k + t,  p = k - c + t,  p = -c - k + t      (t = any constant)
Both spellings of the plaintext (rune spelling: TH, NG, EA ... one rune; letter spelling).
Interrupters, null runes, restarts and unknown offsets do not hurt the test: they only move
the place where a word fits.
Modes:
   word_drag.py control             planted text with shuffled words + noise level
   word_drag.py expr part parts     enumerated number sequences (as in expr_sweep.py)
   word_drag.py text                key texts as rune streams (words of 9 runes or more)"""
import sys, os, re, time, html
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lp
from solved import S
from words2 import word_spans2, rune_spell, plain_spell
ROOT = os.path.join(HERE, "..")
N = 29
LMIN, LMAX = 8, 13
PW = [np.uint64(N) ** np.uint64(i) for i in range(LMAX)]


def code_of(d):
    """d: sequence of differences (0..28) -> one integer"""
    c = 0
    for i, v in enumerate(d):
        c += int(v) * N ** i
    return c


def build_dict(top=60000):
    """two spellings -> for every word length: sorted codes of the difference patterns and of the negated patterns"""
    words = []
    with open(os.path.join(ROOT, "downloads", "wordfreq", "count_1w.txt"), encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            if i >= top:
                break
            w = line.split("\t")[0].strip().upper()
            if w.isalpha() and w.isascii():
                words.append(w)
    raw = open(os.path.join(ROOT, "data", "texts", "emerson_essays1.txt"), encoding="utf-8", errors="replace").read().upper()
    words += re.findall(r"[A-Z]+", raw)
    words = sorted(set(words))
    out = {}
    for sname, spell in (("rune", rune_spell), ("letter", plain_spell)):
        per = {L: (set(), set()) for L in range(LMIN, LMAX + 1)}
        for w in words:
            try:
                p = list(spell(w))
            except Exception:
                continue
            L = len(p)
            if L < LMIN or L > LMAX:
                continue
            d = [(p[i + 1] - p[i]) % N for i in range(L - 1)]
            per[L][0].add(code_of(d)); per[L][1].add(code_of([(-v) % N for v in d]))
        out[sname] = {L: (np.array(sorted(a), dtype=np.uint64), np.array(sorted(b), dtype=np.uint64)) for L, (a, b) in per.items()}
    return out


def cipher_words(texts, lmin=LMIN):
    """texts: list of rune-index arrays with word spans -> per length: matrix of difference rows"""
    per = {}
    for r, spans in texts:
        for a, b in spans:
            L = b - a
            if lmin <= L <= LMAX:
                per.setdefault(L, []).append((r[a + 1:b] - r[a:b - 1]) % N)
    return {L: np.array(v, dtype=np.int64) for L, v in per.items()}


def member(codes, table):
    if len(table) == 0:
        return np.zeros(codes.shape, bool)
    i = np.searchsorted(table, codes); i[i >= len(table)] = len(table) - 1
    return table[i] == codes


PRE = 4                                       # the first PRE differences are tested through a small table, the rest only for survivors
_MASKS = {}


def masks(D):
    """per word length: table over all patterns of the first PRE differences; bit 1 rune/pos, 2 rune/neg, 4 letter/pos, 8 letter/neg"""
    key = id(D)
    if key not in _MASKS:
        out = {}
        for L in range(LMIN, LMAX + 1):
            m = np.zeros(N ** PRE, dtype=np.uint8); bit = 1
            for sn in ("rune", "letter"):
                for t in D[sn][L]:
                    m[(t % np.uint64(N ** PRE)).astype(np.int64)] |= bit; bit <<= 1
            out[L] = m
        _MASKS[key] = out
    return _MASKS[key]


def drag(cw, K, D):
    """cw: per length difference rows; K: key stream (ints).  Returns {(spelling, shape): number of words with a hit}"""
    dK = ((np.diff(np.asarray(K, dtype=np.int64) % N)) % N).astype(np.int32)
    MS = masks(D); res = {(sn, sh): 0 for sn in ("rune", "letter") for sh in ("c+k", "-c-k", "c-k", "k-c")}
    P32 = [np.int32(N ** i) for i in range(PRE)]
    for L, rows in cw.items():
        J = len(dK) - (L - 1) + 1
        if J <= 0:
            continue
        r32 = rows.astype(np.int32); nw = len(rows)
        px = np.zeros((nw, J), dtype=np.int32); py = np.zeros((nw, J), dtype=np.int32)
        for i in range(PRE):
            k = dK[i:i + J][None, :]; c = r32[:, i][:, None]
            x = c + k; x -= N * (x >= N); px += x * P32[i]
            y = c - k; y += N * (y < 0); py += y * P32[i]
        for sign, pre, shapes in ((1, px, ("c+k", "-c-k")), (-1, py, ("c-k", "k-c"))):
            m = MS[L][pre]
            wi, ji = np.nonzero(m)
            if len(wi) == 0:
                continue
            code = pre[wi, ji].astype(np.uint64)
            for i in range(PRE, L - 1):
                v = (rows[wi, i] + sign * dK[ji + i]) % N
                code += v.astype(np.uint64) * PW[i]
            for si, sn in enumerate(("rune", "letter")):
                for ti, sh in enumerate(shapes):
                    hit = member(code, D[sn][L][ti])
                    if hit.any():
                        res[(sn, sh)] += len(np.unique(wi[hit]))
    return res


def drag_slow(cw, K, D):
    """the plain version, kept as a check of drag()"""
    dK = (np.diff(np.asarray(K, dtype=np.int64) % N)) % N
    res = {}
    for L, rows in cw.items():
        J = len(dK) - (L - 1) + 1
        if J <= 0:
            continue
        cx = np.zeros((len(rows), J), dtype=np.uint64); cy = np.zeros((len(rows), J), dtype=np.uint64)
        for i in range(L - 1):
            k = dK[i:i + J][None, :]; c = rows[:, i][:, None]
            cx += ((c + k) % N).astype(np.uint64) * PW[i]
            cy += ((c - k) % N).astype(np.uint64) * PW[i]
        for sn in D:
            pos, neg = D[sn][L]
            for shape, codes, table in (("c+k", cx, pos), ("-c-k", cx, neg), ("c-k", cy, pos), ("k-c", cy, neg)):
                hit = member(codes, table).any(axis=1)
                res[(sn, shape)] = res.get((sn, shape), 0) + int(hit.sum())
    return res


def unsolved(lmin=LMIN):
    texts = []
    for k in range(7, 16):
        texts.append((np.array(lp.idx(S[k]), dtype=np.int64), word_spans2(S[k])))
    return cipher_words(texts, lmin)


def emerson_words(spell, nwords, start=3000):
    raw = open(os.path.join(ROOT, "data", "texts", "emerson_essays1.txt"), encoding="utf-8", errors="replace").read().upper()
    ws = []
    for w in re.findall(r"[A-Z]+", raw)[start:]:
        try:
            ws.append(np.array(spell(w), dtype=np.int64))
        except Exception:
            pass
        if len(ws) >= nwords:
            break
    return ws


def text_stream(path, spell, htm=False):
    raw = open(path, encoding="utf-8", errors="replace").read()
    if htm:
        raw = html.unescape(re.sub(r"<[^>]+>", " ", raw))
    a = raw.find("*** START"); b = raw.find("*** END")
    if a >= 0 and b > a:
        raw = raw[a:b]
    out = []
    for w in re.findall(r"[A-Za-z]+", raw):
        try:
            out += list(spell(w.upper()))
        except Exception:
            pass
    return np.array(out, dtype=np.int64)


def show(res):
    return "  ".join(f"{sn[:1]}:{sh} {v}" for (sn, sh), v in sorted(res.items(), key=lambda kv: -kv[1])[:4])


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "control"
    t0 = time.time(); rng = np.random.default_rng(17)
    D = build_dict(); cw = unsolved()
    nw = sum(len(v) for v in cw.values())
    print(f"dictionary: " + ", ".join(f"{sn} spelling " + "/".join(str(len(D[sn][L][0])) for L in range(LMIN, LMAX + 1)) for sn in D) + f" patterns for {LMIN}..{LMAX} runes")
    print(f"cipher words of {LMIN}-{LMAX} runes in sections 7-15: {nw} (" + ", ".join(f"{L}: {len(cw[L])}" for L in sorted(cw)) + ")", flush=True)
    if mode == "check":
        for i in range(3):
            K = rng.integers(0, N, 13300); t1 = time.time(); a1 = drag(cw, K, D); t2 = time.time(); a2 = drag_slow(cw, K, D); t3 = time.time()
            print("fast", sorted(a1.items()), f"{t2 - t1:.2f}s"); print("slow", sorted(a2.items()), f"{t3 - t2:.2f}s", "equal" if a1 == a2 else "DIFFERENT")
        sys.exit()
    if mode == "control":
        import expr_sweep as E
        K = (E.PR[:13300] - 1)                                  # the totient stream of the solved pages
        for sn, spell in (("rune", rune_spell), ("letter", plain_spell)):
            ws = emerson_words(spell, 2896); pos = 0; enc = []
            for w in ws:                                        # encipher in natural order, c = p + k
                enc.append((w + K[pos:pos + len(w)]) % N); pos += len(w)
            order = rng.permutation(len(enc)); r = np.concatenate([enc[i] for i in order]); spans = []; a = 0
            for i in order:
                spans.append((a, a + len(enc[i]))); a += len(enc[i])
            cwp = cipher_words([(r, spans)]); n = sum(len(v) for v in cwp.values())
            res = drag(cwp, K, D)
            print(f"control, Emerson in {sn} spelling, c = p + phi(prime), words shuffled afterwards: {n} long words; words with a hit: {show(res)}", flush=True)
            # the same with 5 % of the runes replaced at random (interrupters, nulls, retries)
            r2 = r.copy(); m = rng.random(len(r2)) < 0.05; r2[m] = rng.integers(0, N, m.sum())
            res = drag(cipher_words([(r2, spans)]), K, D)
            print(f"   with 5 % of the runes damaged: {show(res)}", flush=True)
        tot = []
        for i in range(12):
            res = drag(cw, rng.integers(0, N, 13300), D); tot.append(res)
        keys = sorted(tot[0])
        print("noise: the real cipher words against 12 random key streams of 13,300 runes; words with a hit per (spelling, shape): mean %.2f, largest %d; sum over the 8 variants: mean %.1f, largest %d"
              % (np.mean([r[k] for r in tot for k in keys]), max(r[k] for r in tot for k in keys), np.mean([sum(r.values()) for r in tot]), max(sum(r.values()) for r in tot)))
        res = drag(cw, K, D)
        print(f"real text against phi(prime): {show(res)}   (sum {sum(res.values())})")
    elif mode == "expr":
        part = int(sys.argv[2]); parts = int(sys.argv[3])
        import expr_sweep as E
        l1 = E.gen_level1(); l2 = E.gen_level2(l1)
        seqs = dict(l1); seqs.update(l2)
        fibm = np.array([int(x % N) for x in E.fib], dtype=np.int64); seqs["fib(n)"] = fibm
        # running sums and neighbour differences of every sequence as further streams
        names = sorted(seqs); todo = []
        for nm in names:
            v = np.asarray(seqs[nm]).astype(np.int64) if seqs[nm].dtype != object else np.array([int(x % N) for x in seqs[nm]], dtype=np.int64)
            todo.append((nm, v % N)); todo.append(("sum " + nm, np.cumsum(v % N) % N)); todo.append(("diff " + nm, np.diff(v) % N))
        todo = todo[part::parts]
        print(f"{len(todo)} streams in this part", flush=True)
        best = []
        for i, (nm, v) in enumerate(todo):
            if len(np.unique(v[:400])) < 4:
                continue
            res = drag(cw, v, D); top = max(res.items(), key=lambda kv: kv[1]); best.append((top[1], sum(res.values()), nm, top[0]))
            if (i + 1) % 100 == 0:
                print(f"  {i + 1} / {len(todo)} streams  [{int(time.time() - t0)}s]", flush=True)
        best.sort(reverse=True)
        print(f"\n{len(best)} streams tested, {len(best) * 8 * nw} word-stream tests. Most words with a hit (noise is about 0-6 per variant; the right stream gives over 150):")
        for b in best[:15]:
            print(f"  {b[0]:4d} words (sum over variants {b[1]:3d})  {b[2]}  [{b[3][0]} spelling, p = {b[3][1]}]")
        print(f"[{int(time.time() - t0)}s]")
    elif mode == "text":
        cw9 = unsolved(9); n9 = sum(len(v) for v in cw9.values())
        srcs = [("Emerson, Essays I", os.path.join(ROOT, "data", "texts", "emerson_essays1.txt"), False), ("Mabinogion", os.path.join(ROOT, "downloads", "mabinogion", "pg5160.txt"), False),
                ("Blake, Marriage", os.path.join(ROOT, "downloads", "blake_marriage", "pg45315.txt"), False), ("Blake, Songs", os.path.join(ROOT, "downloads", "blake_songs", "pg1934.txt"), False),
                ("Liber AL", os.path.join(ROOT, "downloads", "liber_al", "engccxx.htm"), True)]
        print(f"key texts as rune streams, cipher words of 9-13 runes: {n9}", flush=True)
        for nm, p, h in srcs:
            for sn, spell in (("rune", rune_spell), ("letter", plain_spell)):
                K = text_stream(p, spell, h); tot = {}
                for a in range(0, len(K), 40000):
                    res = drag(cw9, K[a:a + 40000 + 14], D)
                    for k, v in res.items():
                        tot[k] = tot.get(k, 0) + v
                # noise: the same stream with its runes shuffled
                Ks = rng.permutation(K); nz = {}
                for a in range(0, len(Ks), 40000):
                    res = drag(cw9, Ks[a:a + 40000 + 14], D)
                    for k, v in res.items():
                        nz[k] = nz.get(k, 0) + v
                print(f"  {nm:18s} as {sn:6s} stream ({len(K)} runes): word hits {show(tot)}   | shuffled stream: {show(nz)}  [{int(time.time() - t0)}s]", flush=True)
        # the solved LP text as key
        sol = np.concatenate([np.array(lp.idx(S[k]), dtype=np.int64) for k in (0, 1, 2, 3, 4, 5, 6, 16, 17)])
        res = drag(cw9, sol, D); print(f"  solved LP cipher runes as stream ({len(sol)} runes): {show(res)}")
        print(f"[{int(time.time() - t0)}s]")
