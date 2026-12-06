"""Correct word segmentation: a line end ('/' + newline) and a page mark do not break a word;
only '-', '.', and other printed non-rune tokens do.  (word_spans in solved.py splits at
line ends, which cuts 452 words of the unsolved text in two.)"""
import sys, os, re
sys.path.insert(0, os.path.dirname(__file__))
import lp
TRANSPARENT = set("/\n%")


def word_spans2(text):
    spans, pos, cur = [], 0, None
    for ch in text:
        if ch in lp.RUNE_IDX:
            if cur is None:
                cur = pos
            pos += 1
        elif ch in TRANSPARENT:
            continue
        else:
            if cur is not None:
                spans.append((cur, pos)); cur = None
    if cur is not None:
        spans.append((cur, pos))
    return spans


def text_words(path):
    raw = open(path, encoding="utf-8", errors="ignore").read().upper()
    return re.findall(r"[A-Z]+", raw)


def rune_spell(w):
    w = w.replace("V", "U").replace("K", "C").replace("QU", "CW").replace("Q", "C").replace("Z", "S")
    return lp.word_key(w)


def plain_spell(w):
    """Letter by letter: no digraph runes (TH, EO, NG, OE, AE, IA, EA are spelled with two runes)."""
    w = w.replace("V", "U").replace("K", "C").replace("QU", "CW").replace("Q", "C").replace("Z", "S")
    return [lp.LAT.index(ch) for ch in w]
