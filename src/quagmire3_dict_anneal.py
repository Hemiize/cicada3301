"""As quagmire_dict_anneal.py, but the plain alphabet is mixed too:
  mode same : pos_A(cipher[j]) = pos_A(plain[j]) + key[j mod 5]      (one alphabet on both sides)
  mode two  : pos_A(cipher[j]) = pos_B(plain[j]) + key[j mod 5]      (two alphabets)
Then pos_A(c[j+5]) - pos_A(c[j]) = pos(p[j+5]) - pos(p[j]) with pos taken in A or B.
Usage: quagmire3_dict_anneal.py same|two [steps] [restarts]     Output: quagmire3_dict_anneal_<mode>.txt"""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from numba import njit, prange
from quagmire_dict_anneal import dictionary, L, first, nw, c0, N, ROOT, LMIN, EPS, LAG
from words2 import rune_spell, text_words


@njit(cache=True)
def _ws(X, m, WD, LF, n0, n1, phi, psi, logeps):
    best = -1e18
    s = np.empty(m, np.int64)
    for j in range(m):
        s[j] = (phi[X[j + 5]] - phi[X[j]]) % 29
    for q in range(n0, n1):
        v = LF[q]
        if v <= best:
            continue
        for j in range(m):
            if (psi[WD[q, j + 5]] - psi[WD[q, j]]) % 29 != s[j]:
                v += logeps
                if v <= best:
                    break
        if v > best:
            best = v
    return best


@njit(cache=True)
def _total(XS, LX, WD, LF, N0, N1, phi, psi, logeps):
    t = 0.0
    for k in range(len(LX)):
        t += _ws(XS[k], LX[k] - 5, WD, LF, N0[k], N1[k], phi, psi, logeps)
    return t


@njit(cache=True)
def _anneal(XS, LX, WD, LF, N0, N1, phi0, psi0, same, steps, t0, t1, logeps, seed):
    np.random.seed(seed)
    phi = phi0.copy(); psi = phi if same else psi0.copy()
    cur = _total(XS, LX, WD, LF, N0, N1, phi, psi, logeps); best = cur; bphi = phi.copy(); bpsi = psi.copy()
    for st in range(steps):
        a = np.random.randint(29); b = np.random.randint(29)
        if a == b:
            continue
        which = 0 if same else np.random.randint(2)
        if which == 0:
            phi[a], phi[b] = phi[b], phi[a]
        else:
            psi[a], psi[b] = psi[b], psi[a]
        tot = _total(XS, LX, WD, LF, N0, N1, phi, psi, logeps)
        t = t0 * (t1 / t0) ** (st / steps)
        if tot >= cur or np.random.random() < np.exp((tot - cur) / t):
            cur = tot
            if cur > best:
                best = cur; bphi = phi.copy(); bpsi = psi.copy()
        else:
            if which == 0:
                phi[a], phi[b] = phi[b], phi[a]
            else:
                psi[a], psi[b] = psi[b], psi[a]
    return best, bphi, bpsi


@njit(parallel=True, cache=True)
def _many(XS, LX, WD, LF, N0, N1, PH, PS, same, steps, t0, t1, logeps, seeds):
    R = len(seeds); out = np.empty(R); phis = np.empty((R, 29), np.int64); psis = np.empty((R, 29), np.int64)
    for r in prange(R):
        b, p, q = _anneal(XS, LX, WD, LF, N0, N1, PH[r], PS[r], same, steps, t0, t1, logeps, seeds[r])
        out[r] = b; phis[r] = p; psis[r] = q
    return out, phis, psis


class Problem3:
    def __init__(self, c, sel, D, top=1500):
        self.words = [t for t in np.where(sel & (L >= LMIN))[0] if int(L[t]) in D]
        nwd = len(self.words); self.XS = np.zeros((nwd, 14), np.int64); self.LX = np.zeros(nwd, np.int64)
        for k, t in enumerate(self.words):
            self.LX[k] = L[t]; self.XS[k, :L[t]] = c[first[t]:first[t] + L[t]]
        off = {}; wd = []; lf = []; o = 0
        for l in sorted(D):
            order = np.argsort(-D[l][1])[:top]
            g = np.zeros((len(order), 14), np.int64); g[:, :l] = D[l][2][order]; wd.append(g); lf.append(D[l][1][order]); off[l] = (o, o + len(order)); o += len(order)
        self.WD = np.concatenate(wd); self.LF = np.concatenate(lf); self.off = off
        self.N0 = np.array([off[int(l)][0] for l in self.LX]); self.N1 = np.array([off[int(l)][1] for l in self.LX]); self.logeps = float(np.log(EPS))

    def total(self, phi, psi):
        return _total(self.XS, self.LX, self.WD, self.LF, self.N0, self.N1, np.asarray(phi, np.int64), np.asarray(psi, np.int64), self.logeps)

    def run(self, rng, same, steps, restarts, t0=3.0, t1=0.2):
        PH = np.stack([rng.permutation(N) for _ in range(restarts)]).astype(np.int64); PS = np.stack([rng.permutation(N) for _ in range(restarts)]).astype(np.int64)
        return _many(self.XS, self.LX, self.WD, self.LF, self.N0, self.N1, PH, PS, same, steps, t0, t1, self.logeps, rng.integers(1, 2 ** 31 - 1, restarts))

    def reads(self, phi, psi):
        out = []
        for k in range(len(self.words)):
            l = int(self.LX[k]); X = self.XS[k, :l]; n0, n1 = self.off[l]; W = self.WD[n0:n1, :l]
            s = (phi[X[LAG:]] - phi[X[:-LAG]]) % N; g = (psi[W[:, LAG:]] - psi[W[:, :-LAG]]) % N
            mis = (g != s).sum(1); q = int((self.LF[n0:n1] + mis * self.logeps).argmax())
            if mis[q] == 0:
                out.append((self.words[k], "-".join(lp.LAT[v] for v in W[q])))
        return out


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "same"
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 60000
    restarts = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    same = mode == "same"
    COVER = float(sys.argv[4]) if len(sys.argv) > 4 else 0.6
    out = open(os.path.join(ROOT, f"quagmire3_dict_anneal_{mode}.txt"), "w", encoding="utf-8")

    def Pr(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); out.write(s + "\n"); out.flush()

    rng = np.random.default_rng(23)
    beta = np.add.reduceat(c0, first) % 2
    D = dictionary()
    Pr(f"mode {mode}; words of {LMIN}+ runes; {steps} steps x {restarts} runs; the 1,500 most frequent dictionary words per length")
    toks = {}
    for wd in text_words(os.path.join(ROOT, "data/texts/emerson_essays1.txt")):
        try:
            r = rune_spell(wd)
        except Exception:
            continue
        toks.setdefault(len(r), []).append(np.asarray(r, dtype=int))
    A = rng.permutation(N); B = A if same else rng.permutation(N); iB = np.argsort(B); x = c0.copy(); flag = np.zeros(nw, bool)
    for t in range(nw):
        l = int(L[t])
        if beta[t] or l not in toks:
            continue
        p = toks[l][rng.integers(len(toks[l]))] if rng.random() < COVER else rng.integers(0, N, l); key = rng.integers(0, N, 5)
        x[first[t]:first[t] + l] = A[(iB[p] + key[np.arange(l) % 5]) % N]; flag[t] = True
    P = Problem3(x, flag, D); tphi = np.argsort(A).astype(np.int64); tpsi = np.argsort(B).astype(np.int64)
    Pr(f"\n== planted: {len(P.words)} words; score of the true alphabets {P.total(tphi, tpsi):+.1f}; of random ones {np.mean([P.total(rng.permutation(N), rng.permutation(N)) for _ in range(5)]):+.1f}")
    sc, phis, psis = P.run(rng, same, steps, restarts)
    Pr("   best scores of the runs: " + " ".join(f"{v:+.1f}" for v in np.sort(sc)[::-1][:8]) + f"; words read without a mismatch by the best: {len(P.reads(phis[int(sc.argmax())], psis[int(sc.argmax())]))}")
    for name, sel in (("even-sum words", beta == 0), ("odd-sum words", beta == 1)):
        P = Problem3(c0, sel, D)
        Pr(f"\n== the text, {name}: {len(P.words)} words; random alphabets score {np.mean([P.total(rng.permutation(N), rng.permutation(N)) for _ in range(5)]):+.1f}")
        sc, phis, psis = P.run(rng, same, steps, restarts); b = int(sc.argmax())
        Pr("   best scores of the runs: " + " ".join(f"{v:+.1f}" for v in np.sort(sc)[::-1][:8]))
        rd = P.reads(phis[b], psis[b]); Pr(f"   words read without a mismatch by the best: {len(rd)}: " + ", ".join(f"{t}:{wd}" for t, wd in rd)[:1500])
        Pr("   cipher alphabet order: " + " ".join(lp.LAT[v] for v in np.argsort(phis[b])) + ("" if same else "   | plain alphabet order: " + " ".join(lp.LAT[v] for v in np.argsort(psis[b]))))
