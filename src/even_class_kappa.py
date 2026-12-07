"""If the words with an even index sum are the ones that use a five-cycle key, is their key a
function of something visible?  Runes of even-sum words (and, separately, of odd-sum words) are
grouped by (place mod 5 [even] or place [odd], X mod m) for many word coordinates X and m = 1..40.
Inside a class a key that depends only on these coordinates is constant, so runes would coincide
1.7 times as often as chance.  z = (coincidences - pairs/29) / sqrt(pairs * 28 / 841).
The earlier test (meta_class_kappa.py) took all words together; if only half of the words follow
the rule, a pair of runes obeys it one time in four and the z-score drops by that factor."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
N = 29
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]; j = Ly["j"].astype(int); sec = Ly["sec"]; cl = Ly["cl"]; ln = Ly["ln"]
n = len(c); wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L)
PR = np.array(lp.PRIME); ws = np.add.reduceat(c, first); wp = np.add.reduceat(PR[c], first); beta = ws % 2
gcl = np.unique(sec * 10000 + cl, return_inverse=True)[1]; gln = np.unique(sec * 10000 + ln, return_inverse=True)[1]
def word_in(g):
    gw = g[first]; out = np.zeros(nw, int); k = 0
    for i in range(nw):
        k = 0 if i == 0 or gw[i] != gw[i - 1] else k + 1; out[i] = k
    return out
def count_same(sel):  # running number among the words of the selection
    return np.cumsum(sel) - 1
ev = beta == 0
COV = {
    "word number (text)": np.arange(nw), "word number in section": word_in(sec), "word number in sentence": word_in(gcl), "word number in line": word_in(gln),
    "number among the words of the same parity (text)": np.where(ev, count_same(ev), count_same(~ev)),
    "word length": L, "length of the word before": np.r_[0, L[:-1]], "length of the word after": np.r_[L[1:], 0],
    "index sum of the word before": np.r_[0, ws[:-1]], "prime sum of the word before": np.r_[0, wp[:-1]],
    "index sum of the word after": np.r_[ws[1:], 0], "prime sum of the word after": np.r_[wp[1:], 0],
    "last rune of the word before": np.r_[0, c[first[1:] - 1]], "first rune of the word after": np.r_[c[first[1:]], 0],
    "index sum of the word itself / 2": ws // 2, "prime sum of the word itself": wp,
    "sentence number": gcl[first], "line number": gln[first], "rune index of the word start (text)": first, "rune index of the word start in line": (first - np.r_[0, np.flatnonzero(np.diff(gln)) + 1][gln[first]]),
    "running prime sum of the earlier words": np.r_[0, np.cumsum(wp)[:-1]], "running index sum of the earlier words": np.r_[0, np.cumsum(ws)[:-1]],
    "running count of runes in earlier words of the same parity": np.where(ev, np.r_[0, np.cumsum(np.where(ev, L, 0))[:-1]], np.r_[0, np.cumsum(np.where(~ev, L, 0))[:-1]]),
}
def zclass(cls, runes):
    key = cls.astype(np.int64) * N + runes
    _, cnt = np.unique(key, return_counts=True); co = (cnt * (cnt - 1) // 2).sum()
    _, cs = np.unique(cls, return_counts=True); pairs = (cs * (cs - 1) // 2).sum()
    return (co - pairs / N) / np.sqrt(pairs * 28 / 841) if pairs > 0 else 0.0, pairs
def run(sel_words, place_fn, label, cc=c):
    m = sel_words[wi]; runes = cc[m]; pl = place_fn(j[m]); W_ = wi[m]; res = []
    for nm, x in COV.items():
        xv = np.asarray(x)[W_]
        for mod in range(1, 41):
            cls = (xv % mod) * 16 + pl
            z, pairs = zclass(cls, runes)
            if pairs >= 2000: res.append((z, nm, mod, pairs))
    res.sort(reverse=True)
    zs = np.array([r[0] for r in res])
    print(f"{label}: {int(m.sum())} runes, {len(res)} class systems; z mean {zs.mean():+.2f}, sd {zs.std():.2f}; largest: " + "; ".join(f"{z:+.2f} {nm} mod {mod}" for z, nm, mod, p in res[:5]))
    return res
rng = np.random.default_rng(4)
run(ev, lambda p: p % 5, "even-sum words, place mod 5")
run(~ev, lambda p: np.minimum(p, 11), "odd-sum words, place")
run(~ev, lambda p: p % 5, "odd-sum words, place mod 5")
run(np.ones(nw, bool), lambda p: p % 5, "all words, place mod 5")
# planted control: even words enciphered with a key that is a function of (word number in sentence mod 7, place mod 5), odd words left as they are
from fingerprint import prose_corpus
eng = np.array(prose_corpus("runes", "train")[:n]); TAB = np.array([rng.permutation(N) for _ in range(35)])
cc = c.copy(); m = ev[wi]; kidx = (COV["word number in sentence"][wi] % 7) * 5 + j % 5
cc[m] = TAB[kidx[m], eng[m]]
r = run(ev, lambda p: p % 5, "control (even words: key from word number in sentence mod 7 and place mod 5)", cc)
r2 = run(np.ones(nw, bool), lambda p: p % 5, "   the same control read with all words together", cc)
