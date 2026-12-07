"""Two-stepper machine, tested without a key guess.
Alphabet of a rune = function of (a mod 5, b mod M): one stepper of order five moves with the
runes (a = place in the word, or the rune count through the text / section / sentence / line),
a second stepper moves with a larger unit (b = word, sentence or line counter, or the rune
count), period M = 1..600.  Runes in the same class share an alphabet, so their index of
coincidence rises to the English value whatever the alphabets are.
Also a = place mod 5 replaced by the full place (no cycle), and M-periodic word counters alone."""
import sys, os, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
sys.stdout.reconfigure(encoding="utf-8")
import cumsum_key as CK
from words2 import text_words, plain_spell
N = 29
Ly = CK.layout(); c = Ly["c"].astype(np.int64); sec = Ly["sec"]; cl = Ly["cl"]; ln = Ly["ln"]; w = Ly["w"]; j = Ly["j"]; n = len(c)


def counter(unit_ids):
    """index of the unit (word / sentence / line) each rune belongs to, counted through the text."""
    ch = np.r_[True, unit_ids[1:] != unit_ids[:-1]]; return np.cumsum(ch) - 1


def within(idx, group):
    """idx counted from the start of each group."""
    ch = np.r_[True, group[1:] != group[:-1]]; start = np.maximum.accumulate(np.where(ch, idx, 0)); return idx - start


gsec = sec.astype(np.int64); gcl = counter(sec * 100000 + cl); gln = counter(sec * 100000 + ln); gw = counter(w)
runes = np.arange(n)
A = {"place in word": j, "rune count, text": runes, "rune count, section": within(runes, gsec), "rune count, sentence": within(runes, gcl), "rune count, line": within(runes, gln)}
B = {"word, text": gw, "word, section": within(gw, gsec), "word, sentence": within(gw, gcl), "word, line": within(gw, gln),
     "sentence, text": gcl, "sentence, section": within(gcl, gsec), "line, text": gln, "line, section": within(gln, gsec)}


def zc(cls, x):
    key = cls * N + x
    nk = np.bincount(cls); nkr = np.bincount(key)
    co = (nkr * (nkr - 1) / 2).sum(); pairs = (nk * (nk - 1) / 2).sum()
    f = np.bincount(x, minlength=N) / len(x); k0 = (f * f).sum()
    return (co - pairs * k0) / np.sqrt(max(pairs * k0 * (1 - k0), 1e-9))


def scan(x, label, t0, Ms=range(1, 601)):
    res = []
    for an, a in A.items():
        for cyc in (5, None):
            av = a % 5 if cyc else np.minimum(a, 14) if an == "place in word" else None
            if av is None: continue
            for bn, b in B.items():
                for M in Ms:
                    cls = av * M + b % M
                    res.append((zc(cls, x), an, "mod 5" if cyc else "full place", bn, M))
    res.sort(key=lambda t: -t[0]); zs = np.array([r[0] for r in res])
    print(f"{label}: {len(res)} tests, largest z {zs.max():.1f}, mean {zs.mean():+.2f}, sd {zs.std():.2f}  [{time.time() - t0:.0f}s]")
    for r in res[:5]: print(f"     z {r[0]:+.1f}  a = {r[1]} ({r[2]}), b = {r[3]}, M = {r[4]}")
    return res


if __name__ == "__main__":
    t0 = time.time(); rng = np.random.default_rng(6)
    real = scan(c, "unread text", t0)
    # null: words of equal length swapped inside each section (keeps doubles deficit and echo)
    L = np.bincount(gw)[gw]; x = c.copy(); first = np.r_[0, np.cumsum(np.bincount(gw))[:-1]]
    for s_ in np.unique(sec):
        for LL in np.unique(L[sec == s_]):
            ws = np.unique(gw[(sec == s_) & (L == LL)]); pw = rng.permutation(ws)
            for a_, b_ in zip(ws, pw): x[first[a_]:first[a_] + LL] = c[first[b_]:first[b_] + LL]
    scan(x, "null (words of equal length swapped inside sections)", t0)
    # planted: English under scrambled alphabets, a = rune count in text mod 5, b = word in section mod 97; half of the runes replaced by noise
    pt = np.array([v for wd in text_words(os.path.join(os.path.dirname(__file__), "..", "data", "texts", "emerson_essays1.txt"))[5000:12000] for v in plain_spell(wd)][:n])
    tab = np.array([[rng.permutation(N) for _ in range(97)] for _ in range(5)])
    y = tab[A["rune count, text"] % 5, B["word, section"] % 97, pt]
    scan(y, "planted (rune count mod 5, word in section mod 97)", t0, Ms=range(90, 105))
    y2 = np.where(rng.random(n) < 0.5, rng.integers(0, N, n), y)
    scan(y2, "planted, half of the runes replaced by noise", t0, Ms=range(90, 105))
