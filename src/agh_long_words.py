"""Do long even-sum words take part in the shared key?  Same-place agreement (places 0-4 only) between
even-sum words up to six even-sum words apart in the same sentence (the 1,095-pair statistic of
even_word_depth2), split by the lengths of the two words: both <= 5 runes, one >= 6, both >= 6.  Also the
cross-word q vs q+5 count (one word >= 6).  Null: even-sum words permuted among same-length slots (unbiased,
no selection of stretches).  Planted control: English stretches under a mod-5 key put into the text."""
import sys, os; sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from agh_common import *

rng = np.random.default_rng(91)
evcl = wcl[ev]
K = 6


def tally(words):
    t = np.zeros((4, 2))   # rows: ss, sl, ll, cyc ; cols equal, total
    for i in range(len(words)):
        x = words[i]
        for g in range(1, K + 1):
            j = i + g
            if j >= len(words) or evcl[j] != evcl[i]: break
            y = words[j]; cat = (len(x) >= 6) + (len(y) >= 6)
            for q in range(min(len(x), len(y), 5)):
                t[cat, 1] += 1; t[cat, 0] += x[q] == y[q]
            for q in range(len(x)):
                for q2 in range(q % P, len(y), P):
                    if q2 != q: t[3, 1] += 1; t[3, 0] += x[q] == y[q2]
    return t


def permute(words):
    out = list(words); Ls = np.array([len(x) for x in words])
    for l in np.unique(Ls):
        ix = np.flatnonzero(Ls == l); p = rng.permutation(ix)
        for i, j in zip(ix, p): out[i] = words[j]
    return out


def report(words, label, nperm=400):
    t = tally(words); nl = np.array([tally(permute(words))[:, 0] for _ in range(nperm)])
    names = ["both <= 5 runes", "one >= 6", "both >= 6", "q vs q+5 (cross-word)"]
    print(label)
    for r in range(4):
        print(f"   {names[r]:24s}: {t[r, 0]:.0f} of {t[r, 1]:.0f} ({100 * t[r, 0] / t[r, 1]:.2f} %); null {nl[:, r].mean():.1f} ± {nl[:, r].std():.1f}; z {(t[r, 0] - nl[:, r].mean()) / nl[:, r].std():+.2f}")
    sys.stdout.flush()


report(EW, "real text, even-sum words, pairs up to 6 apart in one sentence, places 0-4:")
eng = english_words(); SRC = [x for x in (pspell(wd) for wd in eng["emerson"] + eng["mabinogion"]) if x]
for model in ("M5", "EXACT"):
    words = list(EW)
    for s0 in rng.choice(np.arange(0, ne - 12, 24), 13, replace=False):
        st = int(rng.integers(0, len(SRC) - 60)); pw = [x for x in SRC[st:st + 60] if rng.random() < 0.5]
        # keep the real word lengths of the slots: take the next English word of the needed length
        k = 0
        for s in range(s0, s0 + 12):
            need = len(EW[s]);
            while k < len(pw) and len(pw[k]) != need: k += 1
            if k >= len(pw): break
            alph = rng.permutation(N)
        alph = [rng.permutation(N) for _ in range(P if model == "M5" else 16)]
        pool = [x for x in SRC[st:st + 400]]
        for s in range(s0, s0 + 12):
            need = len(EW[s]); cand = [x for x in pool if len(x) == need]
            if not cand: continue
            x = cand[0]; pool.remove(x)
            words[s] = tuple(int(alph[(q % P) if model == "M5" else q][v]) for q, v in enumerate(x))
    report(words, f"planted control ({model} key, 13 stretches of 12 words, English words of the slot lengths):", nperm=200)
