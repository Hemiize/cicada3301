"""Mixed alphabet behind the echo?  If even-sum words are enciphered with a keyed mixed alphabet A slid by
a key of period five inside the word (Quagmire type: position_in_A(cipher) = f(plain) + key), then in the
order of A the differences  pos(c[j+5]) - pos(c[j])  have a fixed uneven distribution (English), while in
the printed order they look flat.  Search an ordering that makes the lag-5 differences of one half of the
even-sum words as uneven as possible (sum of squared counts), then measure the other half with that
ordering.  A real alphabet carries over; a fit to noise does not.
Also for odd-sum words, for lags 1-4 (all words), and on a planted text.   Output: mixed_alphabet_lag5.txt"""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
from words2 import rune_spell, text_words

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Ly = CK.layout(); c0 = Ly["c"].astype(int); n = len(c0); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L)
pos = np.arange(n) - first[wi]; N = 29


def score(phi, x, y):
    h = np.bincount((phi[y] - phi[x]) % N, minlength=N)[1:]
    return float((h.astype(float) ** 2).sum())


def znull(x, y, s, rng, k=300):
    v = np.array([score(rng.permutation(N), x, y) for _ in range(k)]); return (s - v.mean()) / v.std()


def climb(x, y, rng, restarts=30):
    best = -1; bphi = None
    for _ in range(restarts):
        phi = rng.permutation(N); cur = score(phi, x, y); imp = True
        while imp:
            imp = False
            for a in rng.permutation(N):
                for b in rng.permutation(N):
                    if a >= b:
                        continue
                    phi[a], phi[b] = phi[b], phi[a]; s = score(phi, x, y)
                    if s > cur + 1e-9:
                        cur = s; imp = True
                    else:
                        phi[a], phi[b] = phi[b], phi[a]
        if cur > best:
            best = cur; bphi = phi.copy()
    return best, bphi


def pairs(c, lag, sel_words):
    i = np.where((pos + lag < L[wi]) & sel_words[wi])[0]; x = c[i]; y = c[i + lag]; ok = x != y
    return x[ok], y[ok], wi[i][ok]


def test(c, Pr, tag, lag, sel, rng, restarts=30):
    x, y, ww = pairs(c, lag, sel); half = (ww % 2 == 0)
    out = []
    for a, b in ((half, ~half), (~half, half)):
        s, phi = climb(x[a], y[a], rng, restarts)
        out.append((znull(x[a], y[a], s, rng), znull(x[b], y[b], score(phi, x[b], y[b]), rng)))
    ident = znull(x, y, score(np.arange(N), x, y), rng)
    Pr(f"   {tag}: {len(x)} pairs; printed order z {ident:+.1f}; fitted on one half z {out[0][0]:+.1f} / {out[1][0]:+.1f}, on the other half z {out[0][1]:+.1f} / {out[1][1]:+.1f}")
    return out


if __name__ == "__main__":
    out = open(os.path.join(ROOT, "mixed_alphabet_lag5.txt"), "w", encoding="utf-8")

    def Pr(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); out.write(s + "\n"); out.flush()

    rng = np.random.default_rng(6)
    beta = np.add.reduceat(c0, first) % 2
    Pr("== the text (sections 7-15)")
    test(c0, Pr, "lag 5, even-sum words", 5, beta == 0, rng)
    test(c0, Pr, "lag 5, odd-sum words ", 5, beta == 1, rng)
    for lag in (1, 2, 3, 4):
        test(c0, Pr, f"lag {lag}, all words     ", lag, np.ones(nw, bool), rng, restarts=10)
    # planted: English words (rune spelling); even-sum word slots get mixed alphabet A slid by five key runes per word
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
    for variant in ("plain alphabet in normal order", "plain alphabet mixed too"):
        A = rng.permutation(N); B = rng.permutation(N) if variant.endswith("too") else np.arange(N)
        x = c0.copy(); flag = np.zeros(nw, bool)
        for t in range(nw):
            l = int(L[t])
            if beta[t] or l not in by:
                continue
            p = by[l][rng.integers(len(by[l]))]; key = rng.integers(0, N, 5)
            x[first[t]:first[t] + l] = A[(B[p] + key[np.arange(l) % 5]) % N]; flag[t] = True
        Pr(f"\n== planted: mixed cipher alphabet slid by five key runes per word, {variant}")
        test(x, Pr, "lag 5, planted words  ", 5, flag, rng)
        test(x, Pr, "lag 5, other words    ", 5, ~flag, rng)
