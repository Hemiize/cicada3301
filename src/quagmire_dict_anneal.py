"""Keyed mixed cipher alphabet behind the echo, searched with whole dictionary words.
Model as in quagmire_lag5_ll.py: pos_A(cipher[j+5]) - pos_A(cipher[j]) = plain[j+5] - plain[j] inside a word.
Score of an alphabet order: for every long word, log of the frequency-weighted share of dictionary words
whose lag-5 differences agree, a mismatch costing a factor EPS (soft match, so that near-misses guide the
search).  Simulated annealing over the order.  Planted control: is a planted alphabet recovered, and how
does its score compare with the best found?   Usage: quagmire_dict_anneal.py [steps] [restarts]
Output: quagmire_dict_anneal.txt"""
import sys, os, re
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
from words2 import rune_spell, text_words

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Ly = CK.layout(); c0 = Ly["c"].astype(int); n = len(c0); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L)
N = 29; LAG = 5; EPS = 0.03; LMIN = 9


def dictionary(top=30000, skip_emerson=False):
    cnt = {}
    for k, line in enumerate(open(os.path.join(ROOT, "downloads", "wordfreq", "count_1w.txt"), encoding="utf-8", errors="ignore")):
        if k >= top:
            break
        a, _, b = line.partition("\t"); wd = a.strip().upper()
        if re.fullmatch(r"[A-Z]+", wd):
            cnt[wd] = cnt.get(wd, 0) + float(b) / 1e7
    for rel in (["downloads/mabinogion/pg5160.txt", "downloads/kjv_bible/pg10.txt"] + ([] if skip_emerson else ["data/texts/emerson_essays1.txt"])):
        for wd in text_words(os.path.join(ROOT, rel)):
            cnt[wd] = cnt.get(wd, 0) + 1.0
    D = {}
    for wd, f in cnt.items():
        try:
            r = rune_spell(wd)
        except Exception:
            continue
        if LMIN <= len(r) <= 14:
            D.setdefault(len(r), {})[tuple(int(v) for v in r)] = f
    out = {}
    for l, d in D.items():
        W = np.array(list(d.keys())); f = np.array(list(d.values())); f = f / f.sum()
        out[l] = ((W[:, LAG:] - W[:, :-LAG]) % N, np.log(f), W)
    return out


from numba import njit, prange


@njit(cache=True)
def _word_score(X, lx, SG, LF, n0, n1, m, phi, logeps):
    """best over dictionary words n0..n1 of log f + mismatches * log eps"""
    best = -1e18
    s = np.empty(m, np.int64)
    for j in range(m):
        s[j] = (phi[X[j + 5]] - phi[X[j]]) % 29
    for q in range(n0, n1):
        v = LF[q]
        if v <= best:
            continue
        for j in range(m):
            if SG[q, j] != s[j]:
                v += logeps
                if v <= best:
                    break
        if v > best:
            best = v
    return best


@njit(cache=True)
def _anneal(XS, LX, SG, LF, N0, N1, HAS, phi0, steps, t0, t1, logeps, seed):
    np.random.seed(seed)
    nwd = len(LX); phi = phi0.copy(); sc = np.empty(nwd)
    for k in range(nwd):
        sc[k] = _word_score(XS[k], LX[k], SG, LF, N0[k], N1[k], LX[k] - 5, phi, logeps)
    cur = sc.sum(); best = cur; bphi = phi.copy(); new = np.empty(nwd)
    for st in range(steps):
        a = np.random.randint(29); b = np.random.randint(29)
        if a == b:
            continue
        phi[a], phi[b] = phi[b], phi[a]; tot = cur
        for k in range(nwd):
            if HAS[a, k] or HAS[b, k]:
                new[k] = _word_score(XS[k], LX[k], SG, LF, N0[k], N1[k], LX[k] - 5, phi, logeps); tot += new[k] - sc[k]
        t = t0 * (t1 / t0) ** (st / steps)
        if tot >= cur or np.random.random() < np.exp((tot - cur) / t):
            for k in range(nwd):
                if HAS[a, k] or HAS[b, k]:
                    sc[k] = new[k]
            cur = tot
            if cur > best:
                best = cur; bphi = phi.copy()
        else:
            phi[a], phi[b] = phi[b], phi[a]
    return best, bphi


@njit(parallel=True, cache=True)
def _many(XS, LX, SG, LF, N0, N1, HAS, PH, steps, t0, t1, logeps, seeds):
    R = len(seeds); out = np.empty(R); phis = np.empty((R, 29), np.int64)
    for r in prange(R):
        b, p = _anneal(XS, LX, SG, LF, N0, N1, HAS, PH[r], steps, t0, t1, logeps, seeds[r])
        out[r] = b; phis[r] = p
    return out, phis


class Problem:
    def __init__(self, c, sel, D):
        self.words = [t for t in np.where(sel & (L >= LMIN))[0] if int(L[t]) in D]
        nwd = len(self.words); self.XS = np.zeros((nwd, 14), np.int64); self.LX = np.zeros(nwd, np.int64)
        for k, t in enumerate(self.words):
            self.LX[k] = L[t]; self.XS[k, :L[t]] = c[first[t]:first[t] + L[t]]
        ls = sorted(D); off = {}; sg = []; lf = []; self.W = {}; o = 0
        for l in ls:
            order = np.argsort(-D[l][1])                      # most frequent first: early exit works
            g = np.full((len(order), 9), -1, np.int64); g[:, :l - 5] = D[l][0][order]; sg.append(g); lf.append(D[l][1][order]); self.W[l] = D[l][2][order]
            off[l] = (o, o + len(order)); o += len(order)
        self.SG = np.concatenate(sg); self.LF = np.concatenate(lf)
        self.N0 = np.array([off[int(l)][0] for l in self.LX]); self.N1 = np.array([off[int(l)][1] for l in self.LX]); self.off = off
        self.HAS = np.zeros((N, nwd), np.bool_)
        for k in range(nwd):
            self.HAS[np.unique(self.XS[k, :self.LX[k]]), k] = True
        self.logeps = float(np.log(EPS))

    def total(self, phi):
        phi = np.asarray(phi, np.int64)
        return np.array([_word_score(self.XS[k], self.LX[k], self.SG, self.LF, self.N0[k], self.N1[k], self.LX[k] - 5, phi, self.logeps) for k in range(len(self.words))])

    def anneal_many(self, rng, steps, restarts, t0=3.0, t1=0.2):
        PH = np.stack([rng.permutation(N) for _ in range(restarts)]).astype(np.int64)
        seeds = rng.integers(1, 2 ** 31 - 1, restarts)
        return _many(self.XS, self.LX, self.SG, self.LF, self.N0, self.N1, self.HAS, PH, steps, t0, t1, self.logeps, seeds)

    def read(self, phi, k):
        l = int(self.LX[k]); X = self.XS[k, :l]; n0, n1 = self.off[l]
        s = (phi[X[LAG:]] - phi[X[:-LAG]]) % N; mis = (self.SG[n0:n1, :l - 5] != s).sum(1); q = int((self.LF[n0:n1] + mis * self.logeps).argmax())
        return self.W[l][q], int(mis[q])


if __name__ == "__main__":
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 200000
    restarts = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    out = open(os.path.join(ROOT, "quagmire_dict_anneal.txt"), "w", encoding="utf-8")

    def Pr(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); out.write(s + "\n"); out.flush()

    rng = np.random.default_rng(17)
    beta = np.add.reduceat(c0, first) % 2
    D = dictionary()
    Pr("dictionary words by length:", {l: len(D[l][1]) for l in sorted(D)}, f"; words of {LMIN}+ runes; mismatch factor {EPS}; {steps} steps x {restarts} runs")
    toks = {}
    for wd in text_words(os.path.join(ROOT, "data/texts/emerson_essays1.txt")):
        try:
            r = rune_spell(wd)
        except Exception:
            continue
        toks.setdefault(len(r), []).append(np.asarray(r, dtype=int))
    for rep in range(2):
        A = rng.permutation(N); x = c0.copy(); flag = np.zeros(nw, bool)
        for t in range(nw):
            l = int(L[t])
            if beta[t] or l not in toks:
                continue
            p = toks[l][rng.integers(len(toks[l]))]; key = rng.integers(0, N, 5)
            x[first[t]:first[t] + l] = A[(p + key[np.arange(l) % 5]) % N]; flag[t] = True
        P = Problem(x, flag, D); tphi = np.argsort(A).astype(np.int64)
        Pr(f"\n== planted {rep + 1} (Emerson words in the even-sum slots, one mixed alphabet, five key runes per word): {len(P.words)} words")
        Pr(f"   score of the true order {P.total(tphi).sum():+.1f} ({sum(P.read(tphi, k)[1] == 0 for k in range(len(P.words)))} words read without a mismatch); of random orders {np.mean([P.total(rng.permutation(N)).sum() for _ in range(5)]):+.1f}")
        sc, phis = P.anneal_many(rng, steps, restarts)
        for r in np.argsort(-sc)[:4]:
            d = (phis[r] - tphi) % N
            Pr(f"   run: best score {sc[r]:+.1f}; runes placed as in the true order (up to a slide): {np.bincount(d, minlength=N).max()} of 29; words read without a mismatch: {sum(P.read(phis[r], k)[1] == 0 for k in range(len(P.words)))}")
    for name, sel in (("even-sum words", beta == 0), ("odd-sum words", beta == 1)):
        P = Problem(c0, sel, D)
        Pr(f"\n== the text, {name}: {len(P.words)} words; random orders score {np.mean([P.total(rng.permutation(N)).sum() for _ in range(5)]):+.1f}")
        sc, phis = P.anneal_many(rng, steps, restarts)
        Pr("   best scores of the runs: " + " ".join(f"{v:+.1f}" for v in np.sort(sc)[::-1][:8]))
        phi = phis[int(sc.argmax())]
        Pr(f"   words read without a mismatch by the best order: {sum(P.read(phi, k)[1] == 0 for k in range(len(P.words)))}")
        Pr("   best order: " + " ".join(lp.LAT[v] for v in np.argsort(phi)))
        reads = [(P.read(phi, k), P.words[k]) for k in range(len(P.words))]
        Pr("   read: " + ", ".join(f"{t}:" + "-".join(lp.LAT[v] for v in W) for (W, m), t in reads if m == 0)[:1800])
