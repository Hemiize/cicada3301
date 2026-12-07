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


def rune_spell(w, book=True):
    """Rune spelling of an English word.  book=True follows the read sections of the book, which write
    'ing' with the one rune NG (WARNNG, THNGS, BENG: 28 of 28 cases) and 'io' with the rune IA (INSTRUCTIAN,
    BEHAUIARS: 16 of 16).  Until 2026-12-07 this function spelled I-NG and I-O (rune_spell_old)."""
    w = w.replace("V", "U").replace("K", "C").replace("QU", "CW").replace("Q", "C").replace("Z", "S")
    if book:
        w = w.replace("ING", "NG").replace("IO", "IA")
    return lp.word_key(w)


def rune_spell_old(w):
    return rune_spell(w, book=False)


def plain_spell(w):
    """Letter by letter: no digraph runes (TH, EO, NG, OE, AE, IA, EA are spelled with two runes)."""
    w = w.replace("V", "U").replace("K", "C").replace("QU", "CW").replace("Q", "C").replace("Z", "S")
    return [lp.LAT.index(ch) for ch in w]
