"""Chaff or two interleaved texts?  If the odd-sum words were filler (or a second text) and the
even-sum words the real text in its natural order, the subsequence of even-sum words would show
the English order of word lengths that the full sequence lacks: a long word is followed by a
short one (neighbour correlation about -0.14), sentences end on a long word and start with a
short one.  Tested on the subsequence of even-sum words and of odd-sum words.
Control: Emerson (letter spelling) with filler words of English lengths dealt in at the real
positions of the odd-sum words; and Emerson thinned at random (every second word dropped)."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
from words2 import text_words, plain_spell
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rng = np.random.default_rng(3)
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]; sec = Ly["sec"]; cl = Ly["cl"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L)
ws = np.add.reduceat(c, first); beta = ws % 2
sid = sec[first] * 10000 + cl[first]; _, sid = np.unique(sid, return_inverse=True)


def stats(Ls, s):
    """neighbour correlation inside sentences; mean length of first / last word of a sentence."""
    same = s[1:] == s[:-1]
    a, b = Ls[:-1][same], Ls[1:][same]
    r = np.corrcoef(a, b)[0, 1]
    st = np.r_[True, s[1:] != s[:-1]]; en = np.r_[s[1:] != s[:-1], True]
    n = np.bincount(s)[s]; ok = n >= 3
    return r, Ls[st & ok].mean(), Ls[en & ok].mean(), Ls.mean(), int((st & ok).sum()), len(a)


def zperm(Ls, s, R=2000):
    r0 = stats(Ls, s); out = np.array([stats(rng.permutation(Ls), s)[:3] for _ in range(R)])
    return r0, (np.array(r0[:3]) - out.mean(0)) / out.std(0)


def line(name, Ls, s):
    r0, z = zperm(Ls, s)
    print(f"{name:46s} words {len(Ls):5d}  neighbour corr {r0[0]:+.3f} (z {z[0]:+.1f}, {r0[5]} pairs)   first word {r0[1]:.2f} (z {z[1]:+.1f})   last word {r0[2]:.2f} (z {z[2]:+.1f})   mean {r0[3]:.2f}   sentences {r0[4]}")


print("unread text (lengths in runes as printed):")
line("all words", L.astype(float), sid)
for b, nm in ((0, "even-sum words only"), (1, "odd-sum words only")):
    m = beta == b; line(nm, L[m].astype(float), sid[m])
# sections separately for the even-sum subsequence
for k in range(7, 16):
    m = (beta == 0) & (sec[first] == k)
    if m.sum() > 60: line(f"   section {k}, even-sum words", L[m].astype(float), sid[m])
# also: only even-sum words that are direct neighbours in the print
adj = (beta[:-1] == 0) & (beta[1:] == 0) & (sid[:-1] == sid[1:])
print(f"printed neighbours both even-sum: corr {np.corrcoef(L[:-1][adj], L[1:][adj])[0, 1]:+.3f} ({adj.sum()} pairs); both odd-sum: ", end="")
adj = (beta[:-1] == 1) & (beta[1:] == 1) & (sid[:-1] == sid[1:])
print(f"{np.corrcoef(L[:-1][adj], L[1:][adj])[0, 1]:+.3f} ({adj.sum()} pairs)")

# controls from Emerson: sentences split at stops, letter spelling
import re
raw = open(os.path.join(ROOT, "data", "texts", "emerson_essays1.txt"), encoding="utf-8", errors="ignore").read()
sents = []
for s in re.split(r"[.!?]+", raw[20000:]):
    x = [len(re.sub("[^A-Za-z]", "", t)) for t in re.findall(r"[A-Za-z]+(?:['’][A-Za-z]+)*", s)]
    x = [v for v in x if v]
    if x: sents.append(x)
print("\ncontrols (Emerson, letter spelling):")
ne = int((beta == 0).sum())
for trial in range(3):
    st = int(rng.integers(0, len(sents) - 400))
    EL = []; ES = []
    for i, s in enumerate(sents[st:]):
        EL += s; ES += [i] * len(s)
        if len(EL) >= nw: break
    EL = np.array(EL[:nw], float); ES = np.array(ES[:nw])
    line(f"  Emerson natural, {nw} words", EL, ES)
    # (a) the real text is contiguous in the even slots, filler in the odd slots; sentence ids of the print
    EL2 = EL[:ne]; ES2 = sid[beta == 0]
    # sentence breaks of the plaintext are those of Emerson: use Emerson's ids for the truth
    line("  chaff model: real words = even slots", EL2, ES[:ne])
    # (b) thinned: every word kept with probability 1/2
    keep = rng.random(nw) < 0.5
    line("  Emerson thinned at random (half kept)", EL[keep], ES[keep])
