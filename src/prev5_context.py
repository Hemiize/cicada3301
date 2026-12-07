"""Key taken from the previous words, out to eight words back, by parity class.
context_scan.py covered the previous 1-3 words for all words together.  Here: target = rune at
place j (j = 0..4, and all places by j mod 5) of a word of class (all / even-sum / odd-sum);
context = a symbol of the word l words before (l = 1..8, counted in text words and inside the
class): its first, second, third, last rune, the rune at the same place, the rune at place
(j + l) mod length, its index sum mod 29, its length.  Statistic: chi-square of the table
context x rune (non-flat under any tableau if the context picks the alphabet), turned into z
with the table's degrees of freedom; a permutation of the target words gives the null spread.
Control: Emerson enciphered with 29 random alphabets picked by the first runes of the previous
five cipher words (place j uses the word j + 1 back, cycling with period five)."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
from words2 import plain_spell, text_words
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = 29


def scan(words, beta, label):
    nw = len(words); L = np.array([len(x) for x in words])
    feats = {"first rune": np.array([x[0] for x in words]), "second rune": np.array([x[1] if len(x) > 1 else -1 for x in words]),
             "third rune": np.array([x[2] if len(x) > 2 else -1 for x in words]), "last rune": np.array([x[-1] for x in words]),
             "index sum mod 29": np.array([sum(x) % N for x in words]), "length": np.minimum(L, 12)}
    res = []
    for cname, sel in (("all", np.ones(nw, bool)), ("even", beta == 0), ("odd", beta == 1)):
        for count_in in ("text", "class"):
            if cname == "all" and count_in == "class": continue
            idx = np.flatnonzero(sel)
            for l in range(1, 9):
                if count_in == "text": tgt = idx[idx >= l]; src = tgt - l
                else: tgt = idx[l:]; src = idx[:-l]
                for j in list(range(5)) + ["mod5"]:
                    for fname in list(feats) + ["same place", "place j+l"]:
                        T = np.zeros((N + 13, N))
                        for t, s in zip(tgt, src):
                            wt = words[t]; ws_ = words[s]
                            places = range(len(wt)) if j == "mod5" else ([j] if len(wt) > j else [])
                            for pl in places:
                                if fname == "same place": k = ws_[pl] if len(ws_) > pl else -1
                                elif fname == "place j+l": k = ws_[(pl + l) % len(ws_)]
                                else: k = feats[fname][s]
                                if j == "mod5" and fname in feats: k = k if k < 0 else k   # context alone; the place mod 5 is added below
                                if k >= 0: T[k, wt[pl]] += 1
                        T = T[T.sum(1) >= 15]
                        if len(T) < 2: continue
                        E = np.outer(T.sum(1), T.sum(0)) / T.sum(); m = E > 0
                        chi = ((T - E) ** 2 / np.where(m, E, 1))[m].sum(); df = (len(T) - 1) * ((T.sum(0) > 0).sum() - 1)
                        res.append(((chi - df) / np.sqrt(2 * df), cname, count_in, l, j, fname, int(T.sum())))
    res.sort(reverse=True, key=lambda r: r[0])
    zs = np.array([r[0] for r in res])
    print(f"{label}: {len(res)} tables; z mean {zs.mean():+.2f}, sd {zs.std():.2f}; largest:")
    for r in res[:8]: print(f"   z {r[0]:+6.2f}  {r[1]}-sum words, {r[3]} back counted in {r[2]} words, place {r[4]}, context {r[5]}  (n {r[6]})")
    return res


if __name__ == "__main__":
    Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
    wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]
    words = [tuple(c[first[q]:first[q] + L[q]]) for q in range(len(L))]; beta = np.array([sum(x) % 2 for x in words])
    # control
    rng = np.random.default_rng(4)
    pw = [tuple(plain_spell(x)) for x in text_words(os.path.join(ROOT, "data", "texts", "emerson_essays1.txt"))[4000:4000 + len(words)]]
    tab = np.array([rng.permutation(N) for _ in range(N)]); cw = []
    for n, x in enumerate(pw):
        out = []
        for j, p in enumerate(x):
            s = n - 1 - (j % 5); k = cw[s][0] if s >= 0 else 0
            out.append(int(tab[k, p]))
        cw.append(tuple(out))
    scan(cw, np.array([sum(x) % 2 for x in cw]), "control (key = first runes of the previous five cipher words)")
    scan(words, beta, "unread text")
