"""Key word of the same length?  The first-rune rule only knows words of EQUAL length.  If a word
were enciphered rune by rune with a nearby word of the same length as key (any tableau), the
table (key rune at place j, cipher rune at place j) would not be flat.
Pairs: target word of class X, key = the nearest word of class Y with the same length, before
or after, within W = 5 or 12 text words; X, Y in {even, odd}.  Tables pooled over places and
for places 0, 1, 2 alone; also key rune at place j against cipher rune at place j + 1 and
j - 1.  Statistic: chi-square of the 29 x 29 table as z against words permuted among slots of
the same parity and length (200 permutations).
Control: Emerson into the even-sum slots, alphabet of place j picked by the rune at place j of
the last odd-sum word of the same length before it when one stands within 12 words, else fresh
alphabets; odd-sum slots keep the real odd-sum words."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
from words2 import plain_spell, text_words
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = 29; PAD = -1; M = 8


def run(words, label, nperm=200, seed=4):
    nw = len(words); L = np.array([len(x) for x in words]); beta = np.array([sum(x) % 2 for x in words])
    X = np.full((nw, M), PAD)
    for q in range(nw): X[q, :min(L[q], M)] = words[q][:M]
    # pair lists do not depend on the permutation (parity and length stay in their slots)
    specs = []
    for W in (5, 12):
        for tx in (0, 1):
            for ky in (0, 1):
                for side in ("before", "after"):
                    T_, K_ = [], []
                    for n in range(nw):
                        if beta[n] != tx: continue
                        rng_ = range(n - 1, max(n - W, 0) - 1, -1) if side == "before" else range(n + 1, min(n + W, nw - 1) + 1)
                        for m in rng_:
                            if beta[m] == ky and L[m] == L[n]: T_.append(n); K_.append(m); break
                    specs.append((f"target {'even' if tx == 0 else 'odd'}, key = nearest {'even' if ky == 0 else 'odd'} word of the same length {side}, within {W}", np.array(T_), np.array(K_)))

    def stats(Xp):
        out = []
        for name, T_, K_ in specs:
            for mode in ("all places", "place 0", "place 1", "place 2", "key j -> cipher j+1", "key j -> cipher j-1"):
                Tb = np.zeros((N, N))
                if mode.startswith("place"):
                    j = int(mode[-1]); a = Xp[K_, j]; b = Xp[T_, j]; m = (a != PAD) & (b != PAD); np.add.at(Tb, (a[m], b[m]), 1)
                else:
                    sh = 0 if mode == "all places" else 1 if "+1" in mode else -1
                    for j in range(M):
                        if not 0 <= j + sh < M: continue
                        a = Xp[K_, j]; b = Xp[T_, j + sh]; m = (a != PAD) & (b != PAD); np.add.at(Tb, (a[m], b[m]), 1)
                E = np.outer(Tb.sum(1), Tb.sum(0)) / max(Tb.sum(), 1); ok = E > 0
                out.append(((Tb - E) ** 2 / np.where(ok, E, 1))[ok].sum())
        return np.array(out)

    names = [f"{name}; {mode}" for name, _, _ in specs for mode in ("all places", "place 0", "place 1", "place 2", "key j -> cipher j+1", "key j -> cipher j-1")]
    rng = np.random.default_rng(seed)
    groups = {}
    for q in range(nw): groups.setdefault((beta[q], L[q]), []).append(q)
    groups = [np.array(g) for g in groups.values()]
    real = stats(X); nul = []
    for _ in range(nperm):
        p = np.arange(nw)
        for g in groups: p[g] = g[rng.permutation(len(g))]
        nul.append(stats(X[p]))
    nul = np.array(nul); z = (real - nul.mean(0)) / nul.std(0); zn = (nul - nul.mean(0)) / nul.std(0)
    print(f"{label}: {len(z)} tables; z mean {z.mean():+.2f}, sd {z.std():.2f}; largest z in permuted texts {zn.max(1).mean():.2f} +- {zn.max(1).std():.2f}")
    for i in np.argsort(-z)[:8]: print(f"   z {z[i]:+6.2f}  {names[i]}  (pairs {len(specs[i // 6][1])})")


if __name__ == "__main__":
    Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
    wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]
    words = [tuple(c[first[q]:first[q] + L[q]]) for q in range(len(L))]; beta = np.array([sum(x) % 2 for x in words])
    rng = np.random.default_rng(12)
    pool = {}
    for x in text_words(os.path.join(ROOT, "data", "texts", "emerson_essays1.txt"))[4000:40000]:
        s = tuple(plain_spell(x)); pool.setdefault(len(s), []).append(s)
    tab = np.array([[rng.permutation(N) for _ in range(N)] for _ in range(M + 8)])   # [place][key rune] -> alphabet
    cw = list(words); used = {}
    for n in range(len(words)):
        if beta[n] == 1 or len(words[n]) not in pool: continue
        Ln = len(words[n]); i = used.get(Ln, 0); used[Ln] = i + 1; pt = pool[Ln][i % len(pool[Ln])]
        key = None
        for m in range(n - 1, max(n - 12, 0) - 1, -1):
            if beta[m] == 1 and len(words[m]) == Ln: key = words[m]; break
        for _ in range(200):   # redraw fresh parts until the sum is even, so the word stays in its slot class
            cand = tuple(int(tab[min(j, M + 7)][key[j]][p]) if key is not None else int(rng.integers(N)) for j, p in enumerate(pt))
            if sum(cand) % 2 == 0 or key is not None: break
        cw[n] = cand
    run(cw, "control (even-slot words keyed by the last odd-sum word of the same length; parity of the planted words not forced)", nperm=60)
    run(words, "unread text")
