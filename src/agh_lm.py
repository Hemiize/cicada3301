"""Word language model in letter spelling for the agh_ solver: web unigram counts (count_1w) mixed with the
vocabulary of the solved Liber Primus pages, plus a word-bigram model from Emerson, Mabinogion, Blake and the
solved pages (for the contiguous-plaintext variant)."""
import sys, os, math, re
from collections import Counter, defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agh_common import ROOT, english_words, solved_words, pspell

_cache = {}


def unigram(top=30000, w_cicada=0.25):
    key = (top, w_cicada)
    if key in _cache: return _cache[key]
    web = Counter()
    with open(os.path.join(ROOT, "downloads", "wordfreq", "count_1w.txt"), encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= top: break
            wd, n = line.split()
            if not wd.isalpha(): continue
            x = pspell(wd.upper())
            if x: web[x] += float(n)
    sw = Counter(x for x in (pspell(wd) for wd in solved_words()) if x)
    tw = sum(web.values()); ts = sum(sw.values())
    lp_ = {}
    for x in set(web) | set(sw):
        p = (1 - w_cicada) * web.get(x, 0) / tw + w_cicada * sw.get(x, 0) / ts
        lp_[x] = math.log(p)
    _cache[key] = lp_
    return lp_


def bigram(vocab):
    """log P(w2 | w1) with interpolation to the unigram, from the books and the solved pages"""
    toks = []
    for k, ws_ in english_words().items(): toks += ws_
    toks += solved_words() * 5
    xs = [pspell(t) for t in toks]
    big = Counter(); uni = Counter()
    for a, b in zip(xs, xs[1:]):
        if a and b: big[(a, b)] += 1; uni[a] += 1
    return big, uni
