"""agp helper: sentence-segmented word-length corpora.
English (Emerson, Mabinogion, Blake Marriage): tokens with letter-spelling length, rune-spelling length,
apostrophe place, quotation marks; read pages of the LP (runes as printed + letter spelling of the runes);
the unread sections 7-15 from CK.layout() with the marks of agp_punct.json."""
import sys, os, re, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import lp, cumsum_key as CK
from words2 import rune_spell

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATHS = {"emerson": os.path.join(ROOT, "data", "texts", "emerson_essays1.txt"),
         "mabinogion": os.path.join(ROOT, "downloads", "mabinogion", "pg5160.txt"),
         "blake": os.path.join(ROOT, "downloads", "blake_marriage", "pg45315.txt")}
CAP = 12


def _rl(w):
    try:
        return len(rune_spell(w))
    except Exception:
        return len(w)


def english(name):
    """list of sentences; sentence = list of dict(w, ll (letters), rl (runes), apos (letters after the apostrophe or None),
    qo (an opening double quote stands before the word), qc (a closing double quote stands after the word))"""
    t = open(PATHS[name], encoding="utf-8", errors="ignore").read()
    n = len(t); t = t[n // 20: n - n // 20]          # drop Gutenberg header / footer
    t = t.replace('—', ' ').replace('_', ' ').replace('--', ' ')
    # tokens: words (with inner apostrophes), quote chars, sentence ends
    tok = re.findall(r"[A-Za-z]+(?:['’][A-Za-z]+)*|[“”\"]|[.!?]", t)
    sents = []; cur = []; pend_open = False; in_q = False
    for x in tok:
        if x in '.!?':
            if cur: sents.append(cur); cur = []
            continue
        if x in '“”"':
            if x == '“' or (x == '"' and not in_q):
                pend_open = True; in_q = True
            else:
                if cur: cur[-1]['qc'] = True
                elif sents: sents[-1][-1]['qc'] = True; sents[-1][-1]['qc_after_stop'] = True
                in_q = False
            continue
        m = re.match(r"([A-Za-z]+)['’]([A-Za-z]+)$", x)
        apos = None
        if m:
            apos = len(m.group(2)); x = m.group(1) + m.group(2)
        elif "'" in x or '’' in x:
            x = re.sub(r"['’]", "", x)
        w = x.upper()
        cur.append(dict(w=w, ll=len(w), rl=_rl(w), apos=apos, qo=pend_open, qc=False))
        pend_open = False
    if cur: sents.append(cur)
    return sents


def read_pages():
    """read LP pages: sentences of dict(rl = runes as printed, ll = letters of the rune names, w = latin)"""
    import solved
    S, RECIPES = solved.S, solved.RECIPES
    cap = {}
    orig = lp.render

    def grab(text, p):
        cap[id(text)] = list(p); return orig(text, p)
    solved.lp.render = grab
    try:
        solved.run()
    finally:
        solved.lp.render = orig
    sents = []
    for k in RECIPES:
        cur = []; wd = []; it = iter(cap[id(S[k])])
        for ch in S[k] + "-":
            if ch in lp.RUNE_IDX:
                wd.append(next(it))
            elif ch in "/%\n":
                continue
            else:
                if wd:
                    cur.append(dict(w="".join(lp.LAT[v] for v in wd), rl=len(wd), ll=sum(len(lp.LAT[v]) for v in wd), apos=None, qo=False, qc=False))
                    wd = []
                if ch == "." or ch == "&" or ch == "§":
                    if cur: sents.append(cur); cur = []
                elif ch.isdigit() or ch.isalpha():
                    if cur: sents.append(cur); cur = []     # numbers / data blocks: break, skip
        if cur: sents.append(cur)
    return [s for s in sents if s]


def unread():
    """unread sentences from the layout: list of sentences, each a list of global word numbers; plus arrays"""
    Ly = CK.layout(); c = Ly["c"]; w = Ly["w"]; sec = Ly["sec"]; cl = Ly["cl"]; ln = Ly["ln"]
    wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L)
    ws = np.add.reduceat(c, first); beta = ws % 2
    wcl = cl[first]; wsec = sec[first]; wln = ln[first]
    sents = []; cur = [0]
    for k in range(1, nw):
        if wcl[k] != wcl[k - 1]:
            sents.append(cur); cur = []
        cur.append(k)
    sents.append(cur)
    marks = json.load(open(os.path.join(ROOT, "agp_punct.json")))
    return dict(c=c, L=L, first=first, nw=nw, beta=beta, wcl=wcl, wsec=wsec, wln=wln, sents=sents, marks=marks, sec=sec, ln=ln)


def flat(sents, key):
    return [t[key] for s in sents for t in s]
