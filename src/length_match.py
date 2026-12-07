"""Is the unread text a passage of a text we hold?  Key-free test on word lengths alone.
If the plaintext were a known text, the sequence of word lengths (2,896 words) would match it
exactly somewhere; if the words of each sentence were only reordered, the sequence of sentence
lengths and the sets of word lengths per sentence would still match.
Texts: Emerson's Essays, Blake (Marriage, Songs), Liber AL, the Mabinogion, and the read pages
of the book itself.  Spellings: letter by letter and rune spelling (TH, NG, EA ... as one rune).
For every n the number of matching runs of n word lengths is compared with the same count for
the unread lengths in shuffled order (200 shuffles)."""
import sys, os, re, html
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
sys.stdout.reconfigure(encoding="utf-8")
import lp, cumsum_key as CK
from words2 import rune_spell
ROOT = os.path.dirname(os.path.dirname(__file__))
TEXTS = {"Emerson, Essays": "data/texts/emerson_essays1.txt", "Blake, Marriage of Heaven and Hell": "downloads/blake_marriage/pg45315.txt",
         "Blake, Songs": "downloads/blake_songs/pg1934.txt", "Liber AL": "downloads/liber_al/engccxx.htm", "Mabinogion": "downloads/mabinogion/pg5160.txt"}


def sentences(raw, stops=".!?"):
    """List of sentences, each a list of words (letters only, apostrophes dropped)."""
    out = []
    for s in re.split("[" + re.escape(stops) + "]+", raw):
        ws = [re.sub("[^A-Z]", "", w) for w in re.findall(r"[A-Za-z]+(?:['’][A-Za-z]+)*", s.upper())]
        ws = [w for w in ws if w]
        if ws: out.append(ws)
    return out


def lens(sents, spelling):
    f = (lambda w: len(w)) if spelling == "letters" else (lambda w: len(rune_spell(w)))
    return [[f(w) for w in s] for s in sents]


def grams(seq, n):
    a = np.asarray(seq, dtype=np.int64); h = np.zeros(len(a) - n + 1, dtype=np.int64)
    for i in range(n): h = h * 31 + a[i:len(a) - n + 1 + i]
    return h


def count(u, t, n):
    if len(u) < n or len(t) < n: return 0
    return int(np.isin(grams(u, n), np.unique(grams(t, n))).sum())


if __name__ == "__main__":
    rng = np.random.default_rng(5)
    Ly = CK.layout(); w = Ly["w"]; cl = Ly["cl"]; sec = Ly["sec"]
    wi = w - w[0]; ulen = np.bincount(wi); first = np.r_[0, np.cumsum(ulen)[:-1]]
    ucl = cl[first]; usec = sec[first]
    # clause id is numbered inside a section: make it global
    gid = usec * 10000 + ucl; _, ucl_g = np.unique(gid, return_inverse=True)
    usent = [ulen[ucl_g == k].tolist() for k in range(ucl_g.max() + 1)]
    print(f"unread: {len(ulen)} words in {len(usent)} clauses; sentence lengths (first 30): {[len(s) for s in usent][:30]}")
    texts = {}
    for name, rel in TEXTS.items():
        raw = open(os.path.join(ROOT, rel), encoding="utf-8", errors="ignore").read()
        if rel.endswith(".htm"): raw = html.unescape(re.sub(r"<[^>]+>", " ", raw))
        texts[name] = raw
    import solved
    res = solved.run()
    texts["read pages of the book"] = " ".join(t for k, (nm, sk, t, cov) in sorted(res.items()))
    for name, raw in texts.items():
        for stops in (".!?", ".!?;:"):
            sents = sentences(raw, stops)
            for spelling in ("letters", "runes"):
                L = lens(sents, spelling); flat = [x for s in L for x in s]
                if stops == ".!?":
                    line = f"{name} ({len(flat)} words, {spelling}): runs of n word lengths found in the text, real / shuffled mean (max):"
                    for n in (5, 6, 7, 8, 10, 12):
                        real = count(ulen, flat, n)
                        null = [count(rng.permutation(ulen), flat, n) for _ in range(40)]
                        line += f"  n={n}: {real} / {np.mean(null):.1f} ({max(null)})"
                    print(line)
                # sentence level: lengths of sentences in words, and sorted word lengths per sentence
                sl_u = [len(s) for s in usent]; sl_t = [len(s) for s in L]
                line = f"   sentences split at '{stops}' ({len(sl_t)}), {spelling}: runs of n sentence lengths, real / shuffled:"
                for n in (3, 4, 5):
                    real = count(sl_u, sl_t, n); null = [count(rng.permutation(sl_u), sl_t, n) for _ in range(40)]
                    line += f"  n={n}: {real} / {np.mean(null):.1f} ({max(null)})"
                # multisets: sentences of 6+ words with the same sorted word lengths
                tset = {tuple(sorted(s)) for s in L if len(s) >= 6}
                real = sum(tuple(sorted(s)) in tset for s in usent if len(s) >= 6)
                nulls = []
                for _ in range(40):
                    p = rng.permutation(ulen); k = 0; c = 0
                    for s in usent:
                        seg = p[k:k + len(s)]; k += len(s)
                        if len(s) >= 6 and tuple(sorted(seg.tolist())) in tset: c += 1
                    nulls.append(c)
                line += f"; unread sentences (6+ words) whose set of word lengths occurs as a sentence: {real} / {np.mean(nulls):.1f} ({max(nulls)})"
                print(line)
    # control: a passage of Emerson with the unread sentence structure imposed (words reordered inside sentences)
    sents = sentences(texts["Emerson, Essays"]); L = lens(sents, "letters"); flat = [x for s in L for x in s]
    piece = flat[30000:30000 + len(ulen)]
    print(f"control, Emerson passage against Emerson: n=12 runs {count(piece, flat, 12)} of {len(piece) - 11}")
