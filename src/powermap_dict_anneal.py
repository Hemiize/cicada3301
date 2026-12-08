"""Two-sided alphabets in the book's own arithmetic: c = F( G(p) + k[i mod 5] ), where G is a power map
x -> x^e mod 29 (e coprime to 28: the eleven non-trivial bijections of that kind; affine maps change
nothing because they fold into F and the key) and F is any fixed alphabet, found by the dictionary-guided
annealing of quagmire_dict_anneal.py.  One planted case per run shows that the search finds F.
Usage: python src/powermap_dict_anneal.py [steps] [restarts]      Output: powermap_dict_anneal.txt"""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
import quagmire_dict_anneal as Q
from quagmire_dict_anneal import Problem, dictionary, N, LAG, L, first, nw, c0, ROOT
from words2 import rune_spell, text_words

if __name__ == "__main__":
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 100000
    restarts = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    only = [int(v) for v in sys.argv[3].split(",")] if len(sys.argv) > 3 else None
    out = open(os.path.join(ROOT, "powermap_dict_anneal.txt"), "a" if only else "w", encoding="utf-8")

    def Pr(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); out.write(s + "\n"); out.flush()

    rng = np.random.default_rng(41)
    beta = np.add.reduceat(c0, first) % 2
    D0 = dictionary()
    Pr(f"words of {Q.LMIN}+ runes; {steps} steps x {restarts} runs per case")

    def mapped(G):
        return {l: ((G[D0[l][2]][:, LAG:] - G[D0[l][2]][:, :-LAG]) % N, D0[l][1], D0[l][2]) for l in D0}

    toks = {}
    for wd in text_words(os.path.join(ROOT, "data/texts/emerson_essays1.txt")):
        try:
            r = rune_spell(wd)
        except Exception:
            continue
        toks.setdefault(len(r), []).append(np.asarray(r, dtype=int))
    exps = [e for e in range(2, 28) if np.gcd(e, 28) == 1]
    if only:
        exps = only
    for e in exps:
        G = np.array([pow(x, e, N) for x in range(N)])
        D = mapped(G)
        if e in (3, 17):
            A = rng.permutation(N); x = c0.copy(); flag = np.zeros(nw, bool)
            for t in range(nw):
                l = int(L[t])
                if beta[t] or l not in toks:
                    continue
                p = toks[l][rng.integers(len(toks[l]))]; key = rng.integers(0, N, 5)
                x[first[t]:first[t] + l] = A[(G[p] + key[np.arange(l) % 5]) % N]; flag[t] = True
            P = Problem(x, flag, D); tphi = np.argsort(A).astype(np.int64)
            sc, phis = P.anneal_many(rng, steps, restarts); b = int(sc.argmax())
            Pr(f"\nplanted, power {e}: true alphabet scores {P.total(tphi).sum():+.1f}; best run {sc[b]:+.1f}; words read without a mismatch {sum(P.read(phis[b], k)[1] == 0 for k in range(len(P.words)))} of {len(P.words)}; runs that reach the true score: {int((sc >= P.total(tphi).sum() - 1).sum())} of {restarts}")
        row = []
        for name, sel in (("even-sum", beta == 0), ("odd-sum", beta == 1)):
            P = Problem(c0, sel, D)
            sc, phis = P.anneal_many(rng, steps, restarts); b = int(sc.argmax())
            rd = [k for k in range(len(P.words)) if P.read(phis[b], k)[1] == 0]
            row.append(f"{name}: best {sc[b]:+.1f}, next {np.sort(sc)[-2]:+.1f}, words read without a mismatch {len(rd)} of {len(P.words)}" + (" (" + ", ".join("".join(lp.LAT[v] for v in P.read(phis[b], k)[0]) for k in rd[:4]) + ")" if rd else ""))
        Pr(f"power {e:2d}: " + " | ".join(row))
    out.close()
