"""Keyed mixed cipher alphabet behind the echo, searched with the English distribution.
Model: in a word, position_in_A(cipher[j]) = plain[j] + key[j mod 5]  (plain alphabet in normal order).
Then pos(c[j+5]) - pos(c[j]) = plain[j+5] - plain[j], whose distribution in English is known for every
word length and place.  Search the order (simulated annealing) that maximises the log-likelihood of the
lag-5 pairs of one half of the words; measure the other half.  Planted control first: is a planted
alphabet recovered?   Output: quagmire_lag5_ll.txt"""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
from words2 import rune_spell, text_words

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Ly = CK.layout(); c0 = Ly["c"].astype(int); n = len(c0); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L)
pos = np.arange(n) - first[wi]; N = 29; LAG = 5


def tokens(paths):
    out = {}
    for p in paths:
        for wd in text_words(os.path.join(ROOT, p)):
            try:
                r = rune_spell(wd)
            except Exception:
                continue
            if LAG < len(r) <= 14:
                out.setdefault(len(r), []).append(np.asarray(r, dtype=int))
    return out


def tables(tok):
    """log P(difference | length, place), differences 1..28, relative to uniform"""
    T = np.zeros((15, 9, N))
    for l, ws_ in tok.items():
        W = np.stack(ws_)
        for j in range(l - LAG):
            d = (W[:, j + LAG] - W[:, j]) % N; h = np.bincount(d, minlength=N).astype(float); h[0] = 0; h[1:] += 2.0
            T[l, j] = np.log(np.maximum(h, 1e-12) / h.sum() * 28); T[l, j, 0] = 0
    return T


def build_M(c, sel, T):
    i = np.where((pos + LAG < L[wi]) & sel[wi])[0]; x = c[i]; y = c[i + LAG]; ok = x != y
    M = np.zeros((N, N, N))
    np.add.at(M, (x[ok], y[ok]), T[np.minimum(L[wi[i[ok]]], 14), np.minimum(pos[i[ok]], 8)])
    return M, int(ok.sum())


def ll(M, phi):
    d = (phi[None, :] - phi[:, None]) % N                # d[x, y] = phi[y] - phi[x]
    return float(np.take_along_axis(M, d[:, :, None], 2).sum())


def anneal(M, rng, steps=60000, t0=2.0, t1=0.05):
    phi = rng.permutation(N); cur = ll(M, phi); best = cur; bphi = phi.copy()
    for s in range(steps):
        a, b = rng.integers(N, size=2)
        if a == b:
            continue
        phi[a], phi[b] = phi[b], phi[a]; new = ll(M, phi); t = t0 * (t1 / t0) ** (s / steps)
        if new >= cur or rng.random() < np.exp((new - cur) / t):
            cur = new
            if cur > best:
                best = cur; bphi = phi.copy()
        else:
            phi[a], phi[b] = phi[b], phi[a]
    return best, bphi


def znull(M, s, rng, k=400):
    v = np.array([ll(M, rng.permutation(N)) for _ in range(k)]); return (s - v.mean()) / v.std()


def test(c, sel, T, Pr, tag, rng, restarts=6, truth=None):
    words = np.where(sel)[0]; half = np.zeros(nw, bool); half[words[::2]] = True
    res = []
    for a, b in ((sel & half, sel & ~half), (sel & ~half, sel & half)):
        Ma, na = build_M(c, a, T); Mb, nb = build_M(c, b, T)
        best = max((anneal(Ma, rng) for _ in range(restarts)), key=lambda r: r[0])
        res.append((best[0], znull(Ma, best[0], rng), ll(Mb, best[1]), znull(Mb, ll(Mb, best[1]), rng)))
    Mall, nall = build_M(c, sel, T)
    best = max((anneal(Mall, rng) for _ in range(restarts)), key=lambda r: r[0])
    line = f"   {tag}: {nall} pairs.  fitted on one half: {res[0][0]:+.1f} (z {res[0][1]:+.1f}) / {res[1][0]:+.1f} (z {res[1][1]:+.1f}); the same order on the other half: {res[0][2]:+.1f} (z {res[0][3]:+.1f}) / {res[1][2]:+.1f} (z {res[1][3]:+.1f}); all pairs: {best[0]:+.1f}"
    if truth is not None:
        tphi = np.argsort(truth); line += f"; the true order scores {ll(Mall, tphi):+.1f}"
        d = (best[1] - tphi) % N; line += f"; runes placed as in the true order (up to a slide): {np.bincount(d, minlength=N).max()} of 29"
    Pr(line)
    return best


if __name__ == "__main__":
    out = open(os.path.join(ROOT, "quagmire_lag5_ll.txt"), "w", encoding="utf-8")

    def Pr(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); out.write(s + "\n"); out.flush()

    rng = np.random.default_rng(15)
    beta = np.add.reduceat(c0, first) % 2
    T_ctl = tables(tokens(["downloads/kjv_bible/pg10.txt", "downloads/mabinogion/pg5160.txt"]))
    em = tokens(["data/texts/emerson_essays1.txt"])
    Pr("== planted: Emerson words in the even-sum word slots, one mixed cipher alphabet, five key runes per word (tables from other texts)")
    for rep in range(3):
        A = rng.permutation(N); x = c0.copy(); flag = np.zeros(nw, bool)
        for t in range(nw):
            l = int(L[t])
            if beta[t] or l not in em:
                continue
            p = em[l][rng.integers(len(em[l]))]; key = rng.integers(0, N, 5)
            x[first[t]:first[t] + l] = A[(p + key[np.arange(l) % 5]) % N]; flag[t] = True
        test(x, flag, T_ctl, Pr, f"planted {rep + 1}", rng, truth=A)
    T_all = tables(tokens(["data/texts/emerson_essays1.txt", "downloads/kjv_bible/pg10.txt", "downloads/mabinogion/pg5160.txt"]))
    Pr("\n== the text (sections 7-15)")
    b = test(c0, beta == 0, T_all, Pr, "even-sum words", rng)
    Pr("      best order found (even-sum words): " + " ".join(lp.LAT[v] for v in np.argsort(b[1])))
    test(c0, beta == 1, T_all, Pr, "odd-sum words ", rng)
