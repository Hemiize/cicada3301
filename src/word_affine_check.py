"""Each printed word enciphered with its own shift, or its own multiplier and shift
(c = a * p + b, a and b new for every word - for example taken from the number of the word
before).  Then the differences inside a cipher word are a times the differences of the plain
word.  Look every cipher word of 7-13 runes up in the dictionary for all 28 multipliers, both
spellings; compare with the same words with their runes shuffled."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import word_drag as WD
import lp
from solved import S
from words2 import word_spans2
N = 29; rng = np.random.default_rng(4)
WD.LMIN = 7
WD.PW = [np.uint64(N) ** np.uint64(i) for i in range(WD.LMAX)]
D = WD.build_dict()


def words(shuffle=False):
    out = []
    for k in range(7, 16):
        r = np.array(lp.idx(S[k]), dtype=np.int64)
        for a, b in word_spans2(S[k]):
            if 7 <= b - a <= 13:
                w = r[a:b].copy()
                if shuffle:
                    rng.shuffle(w)
                out.append(w)
    return out


def count(ws):
    res = {}; hits = []
    for w in ws:
        L = len(w); d = (w[1:] - w[:-1]) % N
        for a in range(1, N):
            code = np.array([WD.code_of((d * a) % N)], dtype=np.uint64)
            for sn in ("rune", "letter"):
                if WD.member(code, D[sn][L][0])[0]:
                    res[(sn, a)] = res.get((sn, a), 0) + 1; hits.append((sn, a, L, w))
    return res, hits


ws = words(); res, hits = count(ws)
print(f"{len(ws)} cipher words of 7-13 runes; dictionary patterns per length (rune spelling): " + ", ".join(f"{L}: {len(D['rune'][L][0])}" for L in range(7, 14)))
print(f"words that match a dictionary word for some multiplier (a = 1 is a plain shift per word): rune spelling {sum(v for (s, a), v in res.items() if s == 'rune')}, letter spelling {sum(v for (s, a), v in res.items() if s == 'letter')}; with a = 1: {res.get(('rune', 1), 0)} / {res.get(('letter', 1), 0)}; with a = 28 (reversed alphabet): {res.get(('rune', 28), 0)} / {res.get(('letter', 28), 0)}")
print("by length of the matching word: " + ", ".join(f"{L}: {sum(1 for h in hits if h[2] == L)}" for L in range(7, 14)))
sh = []
for _ in range(20):
    r2, h2 = count(words(True)); sh.append((sum(v for (s, a), v in r2.items() if s == "rune"), sum(v for (s, a), v in r2.items() if s == "letter"), r2.get(("rune", 1), 0) + r2.get(("letter", 1), 0)))
sh = np.array(sh); print(f"same words with shuffled runes (20 times): rune spelling {sh[:, 0].mean():.1f} +- {sh[:, 0].std():.1f}, letter spelling {sh[:, 1].mean():.1f} +- {sh[:, 1].std():.1f}; a = 1: {sh[:, 2].mean():.1f}")
# control: Emerson words under their own random multiplier and shift
ew = WD.emerson_words(WD.rune_spell, 4000); ew = [w for w in ew if 7 <= len(w) <= 13][:len(ws)]
enc = [(w * int(rng.integers(1, N)) + int(rng.integers(0, N))) % N for w in ew]; r3, h3 = count(enc)
print(f"control (English words, each with its own multiplier and shift): {len(set(id(h[3]) for h in h3))} of {len(enc)} words found")
