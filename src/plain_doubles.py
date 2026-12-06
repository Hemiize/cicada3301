"""How often is a rune doubled in PLAINTEXT?  If cipher doubles were plaintext doubles (a cipher
on plaintext differences), the 0.63 % inside words and 0.80 % across word breaks of the unsolved
text would have to match.  Measured on the solved LP plaintext and on Emerson, in rune spelling
and letter-by-letter spelling."""
import sys, os, re
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, solved
from solved import S
from words2 import word_spans2, text_words, rune_spell, plain_spell


def rate(words):
    ins = sum(sum(1 for a, b in zip(w, w[1:]) if a == b) for w in words); nin = sum(len(w) - 1 for w in words)
    acr = sum(1 for u, v in zip(words, words[1:]) if u[-1] == v[0]); nac = len(words) - 1
    return f"inside words {ins}/{nin} = {100 * ins / nin:.2f} %, across word breaks {acr}/{nac} = {100 * acr / nac:.2f} %, all {100 * (ins + acr) / (nin + nac):.2f} %"


words = []
for k, (name, fn) in solved.RECIPES.items():
    c = lp.idx(S[k]); spans = solved.word_spans(S[k])
    if fn is None:
        p = solved.solve_section3(c, spans)[3]
    else:
        skips = solved.find_skips(c, spans, solved.KEYFN[k]) if "unencrypted" in name else []
        p = fn(c, skips)
    words += [list(p[a:b]) for a, b in word_spans2(S[k])]
print("solved LP plaintext, rune spelling:   ", rate(words))
DIG = {"TH": "TH", "NG": "NG", "EA": "EA", "EO": "EO", "OE": "OE", "AE": "AE", "IA": "IO"}
lat = [[ch for r in w for ch in (DIG.get(lp.LAT[r], lp.LAT[r]))] for w in words]
print("solved LP plaintext, letter spelling: ", rate(lat))
TW = text_words(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "texts", "emerson_essays1.txt"))[200:40200]
er = []; el = []
for w in TW:
    try:
        a = rune_spell(w)
        if a: er.append(list(a))
    except Exception:
        pass
    w2 = w.replace("V", "U").replace("K", "C").replace("Q", "C").replace("Z", "S")
    el.append(list(w2))
print("Emerson, rune spelling:               ", rate(er))
print("Emerson, letter spelling:             ", rate(el))
un = []
for k in (7, 8, 9, 11, 12, 13, 14, 15):
    c = lp.idx(S[k]); un += [list(c[a:b]) for a, b in word_spans2(S[k])]
print("unsolved cipher text:                 ", rate(un))
