"""Shared helpers for the agh_ (hot stretch) scripts: layout of the unsolved text, even-sum words,
English plaintext in letter spelling, Polya (Dirichlet-multinomial) per-place likelihoods."""
import sys, os, re
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
from words2 import text_words, plain_spell, rune_spell
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = 29
P = 5   # alphabet period inside a word

Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]; sec = Ly["sec"]; cl = Ly["cl"]; ln = Ly["ln"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L)
ws = np.add.reduceat(c, first); beta = ws % 2
wsec = sec[first]; wcl = cl[first]; wln = ln[first]
WORDS = [tuple(int(v) for v in c[first[k]:first[k] + L[k]]) for k in range(nw)]
ev = np.flatnonzero(beta == 0); ne = len(ev)
EW = [WORDS[k] for k in ev]


def wstr(x):
    return "-".join(lp.LAT[v] for v in x)


def english_words(which="all"):
    """English words in letter spelling (lists of rune indices), from the three texts + solved pages."""
    paths = {"emerson": os.path.join(ROOT, "data", "texts", "emerson_essays1.txt"),
             "mabinogion": os.path.join(ROOT, "downloads", "mabinogion", "pg5160.txt"),
             "blake": os.path.join(ROOT, "downloads", "blake_marriage", "pg45315.txt")}
    out = {}
    for k, p in paths.items():
        if which != "all" and k != which: continue
        ws_ = text_words(p)
        n = len(ws_); ws_ = ws_[n // 20: n - n // 20]   # drop Gutenberg header / footer
        out[k] = ws_
    return out


def solved_words():
    import solved
    res = solved.run(); out = []
    for k in sorted(res):
        t = res[k][2].upper()
        out += re.findall(r"[A-Z]+", t)
    return out


def pspell(wd):
    try:
        return tuple(plain_spell(wd))
    except Exception:
        return None


def polya_logpred(n_same, n_tot, alpha):
    """log of (n_same + alpha/N) / (n_tot + alpha)"""
    return np.log(n_same + alpha / N) - np.log(n_tot + alpha)
