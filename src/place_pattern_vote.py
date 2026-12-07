"""c[j] = p[j] + g[j] + a(word):  a shift pattern g by place in the word that is the same for all words
(or for all words of one length, or one kind), plus a free shift per word.  Then
    (c[j+1]-c[j]) - (p[j+1]-p[j]) = g[j+1]-g[j]      for every word.
Every dictionary word of the right length votes for the first four values of that difference pattern; the
true pattern collects one vote per word whose plaintext is in the dictionary, a wrong one about 16.
Variants: counted from the word start or the word end; c = g + a - p; all words / even-sum / odd-sum / per length.
Control: English words enciphered that way.   Output: place_pattern_vote.txt"""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
from lag_signature import build_dictionary, L, first, nw, c0, N, ROOT
from words2 import rune_spell, text_words

K = 4; POW = N ** np.arange(K, dtype=np.int64)


def votes(c, D, sel, end=False, sign=1):
    V = np.zeros(N ** K, dtype=np.int64); used = 0
    for l in range(K + 1, 15):
        if l not in D:
            continue
        W = D[l][:, ::-1] if end else D[l]
        dW = (W[:, 1:K + 1] - W[:, :K]) % N
        for t in np.where((L == l) & sel)[0]:
            X = c[first[t]:first[t] + l]
            if end:
                X = X[::-1]
            dX = (X[1:K + 1] - X[:K]) % N
            v = (dX - sign * dW) % N
            V += np.bincount((v * POW).sum(1), minlength=N ** K); used += 1
    return V, used


def report(Pr, tag, V, used):
    m = V.mean(); sd = V.std(); top = np.argsort(-V)[:3]
    pat = lambda q: [int(q // N ** k % N) for k in range(K)]
    Pr(f"   {tag:46s}: {used:4d} words; votes per pattern {m:.1f} +- {sd:.1f}; most {V[top[0]]} (z {(V[top[0]] - m) / sd:+.1f}) for differences {pat(top[0])}; next {V[top[1]]}, {V[top[2]]}")


def run(c, D, Pr, tag, quick=False):
    beta = np.add.reduceat(c, first) % 2
    Pr(f"\n== {tag}")
    sels = [("all words", np.ones(nw, bool)), ("even-sum words", beta == 0), ("odd-sum words", beta == 1)]
    if not quick:
        sels += [(f"words of {l} runes", L == l) for l in (5, 6, 7, 8)]
    for name, sel in sels:
        for end in (False, True):
            for sign in (1, -1):
                if quick and (end or sign == -1):
                    continue
                V, used = votes(c, D, sel, end, sign)
                report(Pr, f"{name}, from the {'end' if end else 'start'}, {'c = p + g + a' if sign == 1 else 'c = g + a - p'}", V, used)


if __name__ == "__main__":
    out = open(os.path.join(ROOT, "place_pattern_vote.txt"), "w", encoding="utf-8")

    def Pr(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); out.write(s + "\n"); out.flush()

    D, names = build_dictionary()
    run(c0, D, Pr, "the text (sections 7-15)")
    rng = np.random.default_rng(3)
    run(rng.permutation(c0), D, Pr, "runes shuffled", quick=True)
    toks = []
    for wd in text_words(os.path.join(ROOT, "data/texts/emerson_essays1.txt")):
        try:
            r = rune_spell(wd)
        except Exception:
            continue
        if len(r):
            toks.append(np.asarray(r, dtype=int))
    by = {}
    for t in toks:
        by.setdefault(len(t), []).append(t)
    g = rng.integers(0, N, 16); x = c0.copy()
    for t in range(0, nw, 4):                              # every fourth word only
        l = int(L[t])
        if l in by:
            x[first[t]:first[t] + l] = (by[l][rng.integers(len(by[l]))] + g[:l] + rng.integers(N)) % N
    Pr(f"\n(control: every fourth word is an English word + pattern + free shift; true differences {[int(v) for v in (g[1:K + 1] - g[:K]) % N]})")
    run(x, D, Pr, "control", quick=True)
