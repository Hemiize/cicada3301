"""Word length by position relative to the full stops (and to section starts).
English sentences tend to end on a long word and to start with a short one.  If the printed word
breaks and full stops of sections 7-15 are those of an English plaintext in its natural order, the
same profile must show in the cipher text, because the cipher keeps both.
Printed: mean word length and share of words of at most 2 runes at word positions -5..-1 before a
full stop and +1..+5 after it, for the unsolved text, the solved pages and Emerson (rune spelling
and letter spelling), with the z score against words drawn at random from the same text.
Also the same profile shifted: is there ANY offset at which the unsolved text shows the pattern
(stops displaced by a fixed number of words)?"""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from solved import S
from words2 import word_spans2, text_words, rune_spell, plain_spell
rng = np.random.default_rng(5)
POS = list(range(-6, 0)) + list(range(1, 7))


def lp_clauses(secs):
    """list of clauses, each a list of word lengths; only clauses closed by a full stop count as 'ended'"""
    out = []
    for k in secs:
        t = S[k]; spans = word_spans2(t); r = 0; stops = []
        for ch in t:
            if ch in lp.RUNE_IDX:
                r += 1
            elif ch == ".":
                stops.append(r)
        ends = set(stops); cur = []
        for a, b in spans:
            cur.append(b - a)
            if b in ends:
                out.append((cur, True)); cur = []
        if cur:
            out.append((cur, False))
    return out


def text_clauses(path, spell):
    import re
    with open(path, encoding="utf-8", errors="replace") as f:
        raw = f.read()
    out = []
    for sent in re.split(r"[.!?]+", raw):
        ws = []
        for w in re.findall(r"[A-Za-z]+", sent):
            try:
                ws.append(len(spell(w.upper())))
            except Exception:
                pass
        if ws:
            out.append((ws, True))
    return out


def profile(clauses, name):
    allw = np.array([x for c, _ in clauses for x in c]); mu = allw.mean(); sd = allw.std(); p2 = (allw <= 2).mean()
    print(f"{name}: {len(allw)} words in {len(clauses)} clauses ({sum(e for _, e in clauses)} closed by a stop), mean {mu:.2f} runes, share of words with at most 2 runes {p2:.3f}")
    flat = []; idx_end = []; idx_start = []; i = 0
    for c, ended in clauses:
        if i > 0 and prev_ended:
            idx_start.append(i)
        flat += c; i += len(c)
        if ended:
            idx_end.append(i - 1)
        prev_ended = ended
    flat = np.array(flat); n = len(flat); res = {}
    for p in POS:
        if p < 0:
            j = np.array(idx_end) + p + 1          # p = -1: the word right before the stop
        else:
            j = np.array(idx_end) + p              # p = +1: the word right after the stop
        j = j[(j >= 0) & (j < n)]
        v = flat[j]; z = (v.mean() - mu) / (sd / np.sqrt(len(v))); z2 = ((v <= 2).mean() - p2) / np.sqrt(p2 * (1 - p2) / len(v))
        res[p] = (v.mean(), z, (v <= 2).mean(), z2, len(v))
    print("   position      " + "".join(f"{p:+7d}" for p in POS))
    print("   mean length   " + "".join(f"{res[p][0]:7.2f}" for p in POS))
    print("   z             " + "".join(f"{res[p][1]:+7.1f}" for p in POS))
    print("   share <= 2    " + "".join(f"{res[p][2]:7.2f}" for p in POS))
    print("   z             " + "".join(f"{res[p][3]:+7.1f}" for p in POS))
    return flat, idx_end


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    un = lp_clauses(range(7, 16)); so = lp_clauses([0, 1, 2, 3, 4, 5, 6, 16, 17])
    profile(un, "unsolved sections 7-15")
    for k in (7, 8, 9, 11, 12, 13, 14, 15):
        c = lp_clauses([k]); allw = np.array([x for cc, _ in c for x in cc])
        bef = np.array([cc[-1] for cc, e in c if e]); aft = np.array([c[i + 1][0][0] for i in range(len(c) - 1) if c[i][1]])
        print(f"   section {k:2d}: {len(bef):3d} stops; word before {bef.mean():.2f}, word after {aft.mean():.2f}, all {allw.mean():.2f}")
    profile(so, "solved pages")
    em = os.path.join(here, "..", "data", "texts", "emerson_essays1.txt")
    profile(text_clauses(em, rune_spell), "Emerson, rune spelling")
    profile(text_clauses(em, plain_spell), "Emerson, letter spelling")
    # clause length distribution in words
    for nm, c in (("unsolved", un), ("solved", so)):
        L = np.array([len(x) for x, e in c if e])
        print(f"{nm}: clause lengths in words: mean {L.mean():.1f}, median {np.median(L):.0f}, share of clauses with 1-3 words {(L <= 3).mean():.2f}, longest {L.max()}; first ten: {L[:10].tolist()}")
