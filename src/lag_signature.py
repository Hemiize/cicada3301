"""Period inside the word, without a key search.  If a word is enciphered with shifts that repeat every P
runes inside the word (any P shifts), then  cipher[j+P] - cipher[j] = plain[j+P] - plain[j]  for every j
(Beaufort-type: the negative).  For a word of 8 runes and P = 5 a dictionary word matches by chance in
about 1 of 24,389 cases, for 9 runes in 1 of 707,281.  Count the dictionary words whose lag-P signature
equals that of each long cipher word, by kind of word (even / odd index sum), for P = 2..7.
Dictionary: the most frequent English words (word-frequency list), Emerson, the Mabinogion and the King
James Bible, in rune spelling.  Control: English words enciphered with five random shifts per word.
Output: lag_signature.txt"""
import sys, os, re
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
from words2 import rune_spell, text_words

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Ly = CK.layout(); c0 = Ly["c"].astype(int); n = len(c0); w = Ly["w"]; sec = Ly["sec"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L)
N = 29
POW = N ** np.arange(14, dtype=np.int64)


def build_dictionary(top=80000):
    words = []
    fp = os.path.join(ROOT, "downloads", "wordfreq", "count_1w.txt")
    for k, line in enumerate(open(fp, encoding="utf-8", errors="ignore")):
        if k >= top:
            break
        wd = line.split("\t")[0].strip().upper()
        if re.fullmatch(r"[A-Z]+", wd):
            words.append(wd)
    for rel in ("data/texts/emerson_essays1.txt", "downloads/mabinogion/pg5160.txt", "downloads/kjv_bible/pg10.txt"):
        words += text_words(os.path.join(ROOT, rel))
    D = {}; names = {}
    for wd in set(words):
        try:
            r = tuple(int(x) for x in rune_spell(wd))
        except Exception:
            continue
        if 0 < len(r) <= 14:
            D.setdefault(len(r), set()).add(r); names[r] = wd
    return {l: np.array(sorted(v)) for l, v in D.items()}, names


def sig(a, P):
    d = (a[..., P:] - a[..., :-P]) % N
    return (d.astype(np.int64) * POW[:d.shape[-1]]).sum(-1)


def run(c, D, Pr, tag, names=None, show=0, lmin=7):
    beta = np.add.reduceat(c, first) % 2
    Pr(f"\n== {tag}")
    shown = 0
    for P in (5, 2, 3, 4, 6, 7):
        tot = {}
        for l in range(max(lmin, P + 2), 15):
            if l not in D:
                continue
            ds = sig(D[l], P); order = np.argsort(ds); dss = ds[order]
            dneg = sig((-D[l]) % N, P); oneg = np.argsort(dneg); dns = dneg[oneg]
            for t in np.where(L == l)[0]:
                X = c[first[t]:first[t] + l]; s = sig(X, P)
                h1 = np.searchsorted(dss, s, "right") - np.searchsorted(dss, s, "left")
                h2 = np.searchsorted(dns, s, "right") - np.searchsorted(dns, s, "left")
                ex = len(D[l]) / N ** (l - P)
                r = tot.setdefault((int(beta[t]), min(l, 10)), [0, 0, 0, 0.0]); r[0] += 1; r[1] += h1; r[2] += h2; r[3] += ex
                if P == 5 and show and (h1 + h2) and l >= 9 and shown < show and names is not None:
                    a = np.searchsorted(dss, s, "left")
                    for q in list(order[a:a + h1])[:2]:
                        Pr(f"      word {t} ({l} runes, {'even' if beta[t] == 0 else 'odd'} sum) {'-'.join(lp.LAT[x] for x in X)} = {names.get(tuple(int(v) for v in D[l][q]), '?')} + key {'-'.join(lp.LAT[x] for x in ((X - D[l][q]) % N)[:5])}"); shown += 1
                    a = np.searchsorted(dns, s, "left")
                    for q in list(oneg[a:a + h2])[:2]:
                        Pr(f"      word {t} ({l} runes, {'even' if beta[t] == 0 else 'odd'} sum) {'-'.join(lp.LAT[x] for x in X)} = key {'-'.join(lp.LAT[x] for x in ((X + D[l][q]) % N)[:5])} - {names.get(tuple(int(v) for v in D[l][q]), '?')}"); shown += 1
        parts = []
        for kind in (0, 1):
            for lc in sorted({k[1] for k in tot}):
                r = tot.get((kind, lc))
                if r:
                    parts.append(f"{'even' if kind == 0 else 'odd'} {lc}{'+' if lc == 10 else ''}: {r[1]}+{r[2]} of {r[0]} words (chance {r[3]:.2f} each way)")
        Pr(f"   period {P}: matches plain+key / key-plain.  " + ";  ".join(parts))


if __name__ == "__main__":
    out = open(os.path.join(ROOT, "lag_signature.txt"), "w", encoding="utf-8")

    def Pr(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); out.write(s + "\n"); out.flush()

    D, names = build_dictionary()
    Pr("dictionary words by rune length:", {l: len(D[l]) for l in sorted(D)})
    run(c0, D, Pr, "the text (sections 7-15)", names, show=40)
    rng = np.random.default_rng(8)
    run(rng.permutation(c0), D, Pr, "runes shuffled")
    # control: words from Emerson in text order (rune spelling), cut to the text's word lengths where possible; even-sum words get five shifts
    toks = []
    for wd in text_words(os.path.join(ROOT, "data/texts/emerson_essays1.txt")):
        try:
            r = rune_spell(wd)
        except Exception:
            continue
        if len(r):
            toks.append(np.asarray(r, dtype=int))
    by = {}
    for t in toks:
        by.setdefault(len(t), []).append(t)
    x = c0.copy(); beta0 = np.add.reduceat(c0, first) % 2
    for t in range(nw):
        l = int(L[t])
        if l not in by:
            continue
        pt = by[l][rng.integers(len(by[l]))]; j = np.arange(l)
        key = rng.integers(0, N, 5) if beta0[t] == 0 else rng.integers(0, N, l)
        x[first[t]:first[t] + l] = (pt + key[j % len(key)]) % N
    Pr("\n(control: words whose printed sum is even get five random shifts repeated inside the word; the others one shift per rune; the kind labels below follow the new sums, so both kinds hold a half of each)")
    run(x, D, Pr, "control", names, show=6)
