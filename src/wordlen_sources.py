"""Which text does the word-length histogram of sections 7-15 resemble?  Histogram (1..12, 13+)
against Emerson, the Mabinogion, two Blake books, Liber AL and the solved pages, in rune spelling
and in letter spelling; chi-square on 12 degrees, with the spread of the same chi-square for
samples of 2,896 words of the text itself.  Downloaded files are read as plain data."""
import sys, os, re, html
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from solved import S
from words2 import word_spans2, rune_spell, plain_spell
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
UN = list(range(7, 16)); SO = [0, 1, 2, 3, 4, 5, 6, 16, 17]


def hist(a, top=13):
    return np.bincount(np.minimum(np.asarray(a), top).astype(int), minlength=top + 1)[1:].astype(float)


def chi(h, ref):
    e = ref / ref.sum() * h.sum(); m = e > 0
    return float((((h - e) ** 2 / e)[m]).sum())


def gut(path, htm=False):
    raw = open(path, encoding="utf-8", errors="replace").read()
    if htm:
        raw = html.unescape(re.sub(r"<[^>]+>", " ", raw))
    a = raw.find("*** START"); b = raw.find("*** END")
    if a >= 0 and b > a:
        raw = raw[a:b]
    return re.findall(r"[A-Za-z]+", raw)


def lens(words, spell):
    out = []
    for w in words:
        try:
            out.append(len(spell(w.upper())))
        except Exception:
            pass
    return np.array(out)


un = np.concatenate([[b - a for a, b in word_spans2(S[k])] for k in UN]); hu = hist(un)
print("unsolved:        n %5d mean %.2f  %s" % (len(un), un.mean(), " ".join(f"{100 * v / hu.sum():4.1f}" for v in hu)))
srcs = [("Emerson, Essays I", os.path.join(ROOT, "data", "texts", "emerson_essays1.txt"), False), ("Mabinogion", os.path.join(ROOT, "downloads", "mabinogion", "pg5160.txt"), False),
        ("Blake, Marriage", os.path.join(ROOT, "downloads", "blake_marriage", "pg45315.txt"), False), ("Blake, Songs", os.path.join(ROOT, "downloads", "blake_songs", "pg1934.txt"), False),
        ("Liber AL", os.path.join(ROOT, "downloads", "liber_al", "engccxx.htm"), True)]
for nm, p, h in srcs:
    w = gut(p, h)
    for sn, sp in (("runes", rune_spell), ("letters", plain_spell)):
        L = lens(w, sp); hh = hist(L)
        own = [chi(hist(L[i:i + 2896]), hh) for i in range(0, max(1, len(L) - 2896), 2896)] if len(L) > 6000 else []
        print(f"{nm:18s} {sn:7s} n {len(L):6d} mean {L.mean():.2f}  " + " ".join(f"{100 * v / hh.sum():4.1f}" for v in hh) + f"   chi-square of the unsolved histogram against it: {chi(hu, hh):5.0f}" + (f" (own samples: mean {np.mean(own):.0f}, largest {max(own):.0f})" if own else ""))
# solved pages: cipher lengths are rune lengths; letter spelling from the plaintext words
so_r = np.concatenate([[b - a for a, b in word_spans2(S[k])] for k in SO]); hs = hist(so_r)
print(f"{'solved pages':18s} runes   n {len(so_r):6d} mean {so_r.mean():.2f}  " + " ".join(f"{100 * v / hs.sum():4.1f}" for v in hs) + f"   chi-square of the unsolved histogram against it: {chi(hu, hs):5.0f}")
try:
    from words2 import text_words
    pl = []
    for k in SO:
        for w in text_words(S[k]):
            pl.append(w)
    print("   (solved plaintext words available: %d)" % len(pl))
except Exception as e:
    print("   (no plaintext word list for the solved pages here:", e, ")")
