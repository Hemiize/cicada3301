"""Cicada-linked texts as key through word Gematria values (the raw text letters are excluded by the
flat rune counts; word sums are evenly spread and stay possible).
Texts: Mabinogion (PG 5160), Blake's Marriage of Heaven and Hell (PG 45315), Blake's Songs of
Innocence and of Experience (PG 1934), Liber AL vel Legis (sacred-texts HTML), Emerson's Essays I.
Word values: G = Gematria prime sum of the word (rune spelling), R = rune-index sum.
 mode decode : one key value per cipher RUNE, key = word values from every start word; additive
               decode of every section / page start with the shapes and scorer of oeis_decode.py
               (f = v, v-1, v+1, phi(v), prime(v)); planted controls + shuffled nulls.
 mode words  : one key value per cipher WORD, every start word, dictionary score of oeis_words.py.
 mode tabfree: tableau-free chi-square tests of section_sweep.py (laws R and D, each section
               alone, every offset), planted control in section 12.
Usage: text_key.py decode|words|tabfree"""
import sys, os, re, html, time
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from words2 import rune_spell
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DL = os.path.join(ROOT, "downloads")
N = 29
LMAX = 112


def gutenberg(path):
    raw = open(path, encoding="utf-8", errors="ignore").read()
    s = raw.find("*** START"); s = raw.find("\n", s)
    return raw[s:raw.find("*** END")]


def liber_al():
    t = open(os.path.join(DL, "liber_al", "engccxx.htm"), encoding="latin-1").read()
    t = re.sub(r"(?s)<script.*?</script>|<style.*?</style>", "", t)
    t = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", t)))
    a = t.find("Had! The manifestation"); b = t.find("KHONSU", a)
    b = b + 6 if b > 0 else t.find("THE COMMENT", a) + 700
    return t[a:b]


def texts():
    out = {"Mabinogion": gutenberg(os.path.join(DL, "mabinogion", "pg5160.txt")),
           "Blake MHH": gutenberg(os.path.join(DL, "blake_marriage", "pg45315.txt")),
           "Blake Songs": gutenberg(os.path.join(DL, "blake_songs", "pg1934.txt")),
           "Liber AL": liber_al(),
           "Emerson": gutenberg(os.path.join(ROOT, "data", "texts", "emerson_essays1.txt"))}
    res = {}
    PR = np.array(lp.PRIME)
    for k, t in out.items():
        ws = []
        for w in re.findall(r"[A-Za-z]+", t.upper()):
            try:
                r = rune_spell(w)
            except ValueError:
                continue
            if r:
                ws.append(np.array(r))
        res[k] = {"G": np.array([int(PR[w].sum()) for w in ws]), "R": np.array([int(w.sum()) for w in ws])}
    return res


def phi(n):
    r, m, p = n, n, 2
    while p * p <= m:
        if m % p == 0:
            while m % p == 0:
                m //= p
            r -= r // p
        p += 1
    return r - r // m if m > 1 else r


def key_rows(vals):
    """Rows = start words; three transforms of the word value: v, phi(v), prime(v)."""
    P = lp.primes(12000)
    ph = np.array([phi(int(v)) if v > 0 else -1 for v in range(int(vals.max()) + 1)])
    n = len(vals) - LMAX
    idx = np.arange(n)[:, None] + np.arange(LMAX)[None, :]
    V = vals[idx]
    K = np.stack([V % N, np.where(V > 0, ph[V] % N, 0), np.where(V > 0, np.array(P)[np.clip(V - 1, 0, len(P) - 1)] % N, 0)])
    return K.astype(np.int64)


def mode_decode(T):
    import oeis_decode as OD
    rows, labels, vals_all = [], [], []
    for name, d in T.items():
        for f in ("G", "R"):
            K = key_rows(d[f]); rows.append(K); labels += [(name, f, o) for o in range(K.shape[1])]
    K = np.concatenate(rows, axis=1)
    nvalid = np.full((3, K.shape[1]), LMAX, np.int64)
    data = {"K": K, "nvalid": nvalid, "ids": np.arange(K.shape[1])}
    rng = np.random.default_rng(37)
    wins = [w for w in OD.build_windows(rng, data) if w[1] != "ctrl16"]
    out = open(os.path.join(ROOT, "text_decode.txt"), "w", encoding="utf-8")

    def say(s=""):
        print(s); out.write(s + "\n"); out.flush()
    say(f"Texts as key, one word value per cipher rune: {K.shape[1]:,} start words (5 texts x G/R), {len(OD.SHAPES)} shapes, offset 0, {len(wins)} windows")
    allres, summ = [], []
    t0 = time.time()
    for wi, (name, kind, cw, isF, dp, spans, extra) in enumerate(wins):
        bz, bc, bl = OD.sweep(K, nvalid, np.asarray(cw, np.int64), np.asarray(isF, np.bool_), dp, OD.SH, 1, OD.MINL, OD.LM, OD.MU, OD.SD, OD.D)
        ok = bz > -90; order = np.argsort(-bz)[:20]
        line = f"[{wi:3d}] {name[:60]:60s} max z {bz[order[0]]:6.2f}  99.99% {np.quantile(bz[ok], 0.9999):5.2f}  rows {int(ok.sum()):,}"
        if extra:
            row = extra[0]; line += f"  | planted z {bz[row]:.2f} rank {int((bz > bz[row]).sum()) + 1}"
        say(line + f"  [{time.time() - t0:.0f}s]")
        summ.append((kind, float(bz[order[0]])))
        for r in order:
            allres.append((float(bz[r]), wi, int(r), int(bc[r]), int(bl[r])))
    say(f"\nNoise reference (shuffled windows): {max(s for k, s in summ if k == 'null'):.2f}")
    for kind in ("plant", "real"):
        say(f"\n==== top on {kind} windows ====")
        for zz, wi, r, code, L in sorted([x for x in allres if wins[x[1]][1] == kind], reverse=True)[:15 if kind == "real" else 3]:
            name, _, cw, isF, dp, spans, _ = wins[wi]
            p, nf = OD.decode(K[:, r], np.asarray(cw, np.int64), isF, dp, code // 64, code % 64, L)
            txt, cov = OD.words_text(p, spans) if spans else (lp.to_latin(p), 0.0)
            say(f"z {zz:6.2f}  {name}  key {labels[r]}  {OD.SHAPES[code // 64][4]}  dict {cov:.0%}\n        {txt[:200]}")


def mode_words(T):
    import oeis_words as OW
    import oeis_decode as OD
    from solved import S
    from words2 import word_spans2
    rows, labels = [], []
    for name, d in T.items():
        for f in ("G", "R"):
            K = key_rows(d[f]); rows.append(K); labels += [(name, f, o) for o in range(K.shape[1])]
    K = np.concatenate(rows, axis=1); nvalid = np.full((3, K.shape[1]), LMAX, np.int64)
    rng = np.random.default_rng(41)
    out = open(os.path.join(ROOT, "text_words.txt"), "w", encoding="utf-8")

    def say(s=""):
        print(s); out.write(s + "\n"); out.flush()
    wins = []
    for k in (7, 8, 9, 11, 12, 13, 14, 15):
        c = np.array(lp.idx(S[k]))
        wins.append((f"sec {k}", "real", [c[a:b] for a, b in word_spans2(S[k])[:OW.NW]], None))
    allc = np.concatenate([lp.idx(S[k]) for k in range(7, 16)]); sp = word_spans2(S[15])[:OW.NW]
    for j in range(3):
        c = rng.permutation(allc); wins.append((f"NULL {j}", "null", [c[a:b] for a, b in sp], None))
    ew = [np.array(rune_spell(w)) for w in OW._emer[int(len(OW._emer) * 0.9):]]
    for sh in (0, 1, 2, 9, 12):
        tr, scs, sk, t = OD.SH[sh]; row = int(rng.integers(K.shape[1])); a = int(rng.integers(0, len(ew) - 100))
        cw = [(scs * (w - sk * K[tr, row, i] - t)) % N for i, w in enumerate(ew[a:a + OW.NW])]
        wins.append((f"PLANT {OD.SHAPES[sh][4]} key {labels[row]}", "plant", cw, row))
    say(f"Texts as key, one word value per cipher word: {K.shape[1]:,} start words, {len(OD.SHAPES)} shapes")
    res = []
    for name, kind, cw, row in wins:
        bz, bc, bl = OW.sweep(K, nvalid, OW.tables(cw), OD.SH, 1, OW.MINW)
        o = int(bz.argmax())
        line = f"{name[:60]:60s} max z {bz[o]:6.2f} ({labels[o]}, {OD.SHAPES[bc[o] // 64][4]})  99.99% {np.quantile(bz[bz > -90], 0.9999):5.2f}"
        if row is not None:
            line += f"  | planted z {bz[row]:.2f} rank {int((bz > bz[row]).sum()) + 1}"
        say(line)
        if kind == "real":
            tr, scs, sk, t = OD.SH[bc[o] // 64]
            dec = [lp.to_latin(list((scs * w + sk * K[tr, o, i] + t) % N)) for i, w in enumerate(cw[:bl[o]])]
            say("        " + " ".join(dec)[:200])


def mode_tabfree(T):
    import section_sweep as SS
    t0 = time.time()
    streams = {f"{n} {f}": d[f] % N for n, d in T.items() for f in ("G", "R")}
    only = os.environ.get("TEXTS")
    ctrl = not os.environ.get("NOCTRL")
    # control: Mabinogion G at word offset 4321 as key under law R (any tableau) and law D (key subtracted), section 12, 10 % nulls
    rng = np.random.default_rng(5)
    from fingerprint import prose_corpus
    c, idx, place = SS.DATA[12]; nr = len(c); saved = c.copy()
    s0 = streams["Mabinogion G"]
    for law, kind in ((("R", "tab"), ("D", "minus"), ("D", "tab")) if ctrl else ()):
        eng = np.array(prose_corpus("runes", "test")[:nr]); nulls = rng.random(nr) < 0.10
        key = s0[4321 + idx[law]]
        if kind == "tab":
            TAB = np.array([rng.permutation(N) for _ in range(N)]); enc = TAB[key, eng]
        else:
            enc = (eng + key) % N
        c[:] = np.where(nulls, rng.integers(0, N, nr), enc)
        acc = SS.sweep({"Mabinogion G": s0, "Blake MHH G": streams["Blake MHH G"]}, 20000, f"CONTROL law {law} {kind}, planted Mabinogion G offset 4321, section 12", t0, secs=[12], laws=law)
        c[:] = saved
        print(f"   (planted law {law} {kind})"); sys.stdout.flush()
    if only:
        streams = {k: v for k, v in streams.items() if k.split(" ")[0] in only.split(",") or k in only.split(",")}
    acc = SS.sweep(streams, 10 ** 6, "texts G/R, laws R and D, every offset, each section alone", t0, laws="RD")
    print(f"[{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    T = texts()
    for k, d in T.items():
        print(f"{k}: {len(d['G']):,} words; first G values {list(d['G'][:8])}")
    {"decode": mode_decode, "words": mode_words, "tabfree": mode_tabfree}[sys.argv[1]](T)
