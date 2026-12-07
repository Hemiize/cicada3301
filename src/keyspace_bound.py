"""How many different keys can a word have?  If a word's alphabets are chosen among K equally likely settings
(a device with K positions, a table with K rows, K key words), two words of the same length share the whole
setting once in K pairs, and then they are identical in print whenever their plaintext words are identical.
English repeats short words very often, so identical short printed words measure 1/K.
Counts identical printed words of 1-4 runes inside each kind (even-sum, odd-sum) and over all words, against
random flat words of the same lengths and kinds; converts the excess into a lower bound for K using the rate
at which English words of that length are identical (Emerson and the read pages, rune spelling).
Output: keyspace_bound.txt"""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
from words2 import rune_spell, text_words

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Ly = CK.layout(); c = Ly["c"].astype(int); n = len(c); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L)
ws = np.add.reduceat(c, first); beta = ws % 2
N = 29


def ident(words):
    """number of pairs of identical words in a list of tuples"""
    d = {}
    for x in words:
        d[x] = d.get(x, 0) + 1
    return sum(v * (v - 1) // 2 for v in d.values())


def eng_rate(l, path, cap=200000):
    ws_ = []
    for x in text_words(os.path.join(ROOT, path))[:cap]:
        try:
            y = tuple(rune_spell(x))
        except Exception:
            continue
        if len(y) == l:
            ws_.append(y)
    m = len(ws_)
    return ident(ws_) / (m * (m - 1) / 2) if m > 1 else float("nan"), m


if __name__ == "__main__":
    out = open(os.path.join(ROOT, "keyspace_bound.txt"), "w", encoding="utf-8")

    def P(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); out.write(s + "\n"); out.flush()

    rng = np.random.default_rng(8)
    P("identical printed words (pairs), against random flat words of the same kind and length (2,000 draws)")
    for l in (1, 2, 3, 4):
        rE, mE = eng_rate(l, "data/texts/emerson_essays1.txt"); rL, mL = eng_rate(l, "data/lp_translation.txt")
        for kind, kn in ((0, "even-sum"), (1, "odd-sum"), (2, "all words")):
            sel = np.where((L == l) & ((beta == kind) if kind < 2 else True))[0]
            W = [tuple(c[first[t]:first[t] + l]) for t in sel]; m = len(W); pairs = m * (m - 1) // 2
            obs = ident(W)
            # null: random words with the same parity of the index sum as each real word
            null = []
            par = beta[sel]
            for _ in range(2000):
                x = rng.integers(0, N, (m, l)); bad = (x.sum(1) % 2) != par
                while bad.any():
                    x[bad] = rng.integers(0, N, (int(bad.sum()), l)); bad = (x.sum(1) % 2) != par
                null.append(ident([tuple(r) for r in x]))
            null = np.array(null); exc = obs - null.mean(); up = max(exc, 0.0) + 2 * max(null.std(), 1.0)
            line = f"  {l} rune(s), {kn:9s}: {m:4d} words, {pairs:6d} pairs; identical {obs:4d}; random {null.mean():6.1f} ± {null.std():4.1f} (z {exc / null.std():+.1f})"
            for nm, r in (("Emerson", rE), ("read pages", rL)):
                if r == r and r > 0:
                    kmin = pairs * r / max(up, 1e-9)
                    line += f"; English ({nm}) repeats {r * 100:.1f} % -> one key for all would give {pairs * r:.0f}; K at least {kmin:.0f}"
            P(line)
    P("\n(K at least = pairs x English repeat rate / (excess + 2 sd); for the 'all words' rows the two kinds are pooled.)")
