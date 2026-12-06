"""Is the key the same at positions j and j+g inside a word (g = 1..8)?  Then
c_(j+g) - c_j = p_(j+g) - p_j for those pairs.  Likelihood-ratio test of the cipher's
within-word lag-g differences against the English within-word lag-g difference
distribution (Emerson, rune and letter spelling), mixture weight lambda fitted;
null: runes shuffled between words of the same length class (keeps everything else)."""
import sys, os, re
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
from words2 import word_spans2
N = 29
rng = np.random.default_rng(31)
words = []
for k in range(7, 16):
    c = np.array(lp.idx(S[k]))
    for a, b in word_spans2(S[k]):
        words.append(c[a:b])
raw = open(os.path.join(os.path.dirname(__file__), "..", "data", "texts", "emerson_essays1.txt"), encoding="utf-8", errors="ignore").read()
raw = raw[raw.find("*** START"):raw.find("*** END")].upper().replace("V", "U").replace("K", "C").replace("QU", "CW").replace("Q", "C").replace("Z", "S")
single = {ch: lp.word_key(ch)[0] for ch in "FUORCGWHNIJPXSTBEMLDAY"}
eng = {"runes": [], "letters": []}
for w in re.findall(r"[A-Z]+", raw):
    try:
        eng["runes"].append(lp.word_key(w))
    except ValueError:
        pass
    try:
        eng["letters"].append([single[ch] for ch in w])
    except KeyError:
        pass

def hist(ws, g):
    h = np.zeros(N)
    for w in ws:
        if len(w) > g:
            w = np.asarray(w); np.add.at(h, (w[g:] - w[:-g]) % N, 1)
    return h

def best_llr(h, E):
    best = (0.0, 0.0)
    for lam in np.linspace(0.02, 1.0, 50):
        q = lam * E + (1 - lam) / N
        l = float((h * np.log(q * N)).sum())
        if l > best[0]:
            best = (l, lam)
    return best

for sp in ("runes", "letters"):
    print("English model:", sp, "spelling")
    for g in range(1, 9):
        E = hist(eng[sp], g) + 0.5; E /= E.sum()
        h = hist(words, g)
        if g == 1:
            # the doubles rule removes zeros: compare without the zero bin
            E = E.copy(); E[0] = 0; E /= E.sum(); h = h.copy(); h[0] = 0
            E = np.where(E > 0, E, 1e-9)
        l, lam = best_llr(h, E)
        # null: permute the runes over all word positions (destroys every within-word relation)
        flat = np.concatenate(words); sims = []
        for _ in range(200):
            f = rng.permutation(flat); pos = 0; ws = []
            for w in words:
                ws.append(f[pos:pos + len(w)]); pos += len(w)
            hs = hist(ws, g)
            if g == 1:
                hs[0] = 0
            sims.append(best_llr(hs, E)[0])
        sims = np.array(sims)
        print(f"   lag {g}: pairs {int(h.sum())}, best LLR {l:6.2f} at lambda {lam:.2f}; shuffled: mean {sims.mean():.2f}, 95 % {np.quantile(sims, 0.95):.2f}, max {sims.max():.2f}; P(>= real) = {np.mean(sims >= l):.3f}")
        sys.stdout.flush()
