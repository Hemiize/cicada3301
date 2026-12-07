"""Each word enciphered with a run of a number sequence, started anywhere.  key = nine or more consecutive
terms (mod 29) of any OEIS sequence (the terms themselves, phi of the terms, or the prime with that
number), read forwards or backwards; the start is free for every word.  For a cipher word of 9+ runes and
every dictionary word, the implied key must be such a run.  Checked on the first nine runes.
p = c - k, c + k, k - c.   Control: English words enciphered with runs of random sequences.
Output: oeis_run_key.txt"""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
from lag_signature import build_dictionary, L, first, nw, c0, N, ROOT
from words2 import rune_spell, text_words

G = 9; POW = N ** np.arange(G, dtype=np.int64)


def grams(K):
    out = []
    for rev in (False, True):
        M = K[:, ::-1] if rev else K
        for s in range(M.shape[1] - G + 1):
            blk = M[:, s:s + G]; ok = (blk >= 0).all(1)
            out.append((blk[ok].astype(np.int64) * POW).sum(1))
        out = [np.unique(np.concatenate(out))]
    return out[0]


def count(c, D, S, show=None):
    res = {"p = c - k": 0, "p = c + k": 0, "p = k - c": 0}; words = 0
    for t in np.where(L >= G)[0]:
        l = int(L[t])
        if l not in D:
            continue
        words += 1; X = c[first[t]:first[t] + G]; W = D[l][:, :G]
        for name, K in (("p = c - k", (X - W) % N), ("p = c + k", (W - X) % N), ("p = k - c", (X + W) % N)):
            code = (K.astype(np.int64) * POW).sum(1); idx = np.searchsorted(S, code); idx[idx >= len(S)] = len(S) - 1
            hit = S[idx] == code; res[name] += int(hit.any())
            if show is not None and hit.any():
                q = int(np.where(hit)[0][0]); show.append((int(t), name, tuple(int(v) for v in D[l][q]), [int(v) for v in K[q]]))
    return res, words


if __name__ == "__main__":
    out = open(os.path.join(ROOT, "oeis_run_key.txt"), "w", encoding="utf-8")

    def Pr(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); out.write(s + "\n"); out.flush()

    D, names = build_dictionary()
    z = np.load(os.path.join(ROOT, "oeis_cache.npz"), allow_pickle=True)
    rng = np.random.default_rng(14)
    S = np.unique(np.concatenate([grams(z[k].astype(np.int16)) for k in ("K0", "Kphi", "Kp")]))
    Pr(f"distinct runs of {G} terms (mod 29) in {len(z['ids']):,} sequences x 3 transforms x 2 directions: {len(S):,}  (share of all possible runs: {len(S) / N ** G:.2e})")
    show = []
    r, words = count(c0, D, S, show); Pr(f"the text: {words} words of {G}+ runes; words with a solution: {r}")
    for t, name, wd, K in show[:12]:
        Pr(f"      word {t} {name}: plain {names.get(wd, '?')}, key {K}")
    for _ in range(2):
        r2, _ = count(rng.permutation(c0), D, S); Pr(f"runes shuffled: {r2}")
    toks = {}
    for wd in text_words(os.path.join(ROOT, "data/texts/emerson_essays1.txt")):
        try:
            rr = rune_spell(wd)
        except Exception:
            continue
        toks.setdefault(len(rr), []).append(np.asarray(rr, dtype=int))
    K0 = z["K0"]; x = c0.copy(); planted = 0
    for t in np.where(L >= G)[0][::2]:
        l = int(L[t])
        if l not in toks:
            continue
        while True:
            row = K0[rng.integers(len(K0))]; s = rng.integers(0, 112 - l)
            if (row[s:s + l] >= 0).all():
                break
        x[first[t]:first[t] + l] = (toks[l][rng.integers(len(toks[l]))] + row[s:s + l]) % N; planted += 1
    r3, _ = count(x, D, S); Pr(f"control ({planted} words enciphered with a run of a random sequence from a random start, c = p + k): {r3}")
