"""Large English word set in LP rune spelling (from Emerson + the solved LP text)."""
import os, re, sys
sys.path.insert(0, os.path.dirname(__file__))
import lp
from collections import Counter

def _words():
    path = os.path.join(os.path.dirname(__file__), "..", "data", "texts", "emerson_essays1.txt")
    raw = open(path, encoding="utf-8", errors="ignore").read()
    s, e = raw.find("*** START"), raw.find("*** END")
    raw = raw[s:e].upper().replace("V", "U").replace("K", "C").replace("Q", "CW").replace("Z", "S")
    c = Counter()
    for w in re.findall(r"[A-Z]+", raw):
        for v in {w, w.replace("ING", "NG"), w.replace("IO", "IA"), w.replace("ING", "NG").replace("IO", "IA")}:
            try:
                c[tuple(lp.word_key(v))] += 1
            except ValueError:
                pass
    from words import WORD_IDS
    for w in WORD_IDS:
        c[tuple(w)] += 5
    return c

COUNTS = _words()
DICT = {w for w, n in COUNTS.items() if n >= 2 or len(w) >= 6}
