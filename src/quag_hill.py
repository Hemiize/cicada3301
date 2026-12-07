"""Type III square with ANY alphabet: is there a numbering a of the runes such that a(c1) - a(c2) for runes five
apart in even-sum words follows the English table of a(p1) - a(p2)?  Hill-climb over a (swaps), many starts.
Compared with the same search on shuffled pairs and on planted texts (random alphabet, same number of pairs);
for the planted texts also: is the true alphabet found (up to shift and reflection)?
Usage: quag_hill.py text|null|control SEED     Output: quag_hill_<mode><seed>.txt"""
import sys, os, time
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_a = sys.argv; sys.argv = ["x"]
import quag_alphabets as Q
sys.argv = _a
N = 29; E = Q.E
ai, bi, Jw = Q.ai, Q.bi, Q.Jw
SW = [(i, j) for i in range(N) for j in range(i + 1, N)]

def score_many(AL, A, B):
    D = Q.tables(AL); LD = np.log(28 * D / D.sum(1, keepdims=True))
    d = (AL[:, A] - AL[:, B]) % N
    return np.take_along_axis(LD, d - 1, axis=1).sum(1)

def climb(A, B, rng, starts=12):
    best = (-1e9, None)
    for s in range(starts):
        al = rng.permutation(N); cur = score_many(al[None, :], A, B)[0]
        while True:
            C = np.repeat(al[None, :], len(SW), 0)
            for k, (i, j) in enumerate(SW): C[k, i], C[k, j] = al[j], al[i]
            sc = score_many(C, A, B); k = int(sc.argmax())
            if sc[k] <= cur + 1e-9: break
            al = C[k].copy(); cur = sc[k]
        if cur > best[0]: best = (cur, al.copy())
    return best

if __name__ == "__main__":
    mode = sys.argv[1]; seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    rng = np.random.default_rng(500 + seed); t0 = time.time()
    out = open(os.path.join(Q.K.ROOT, f"quag_hill_{mode}{seed}.txt"), "w", encoding="utf-8")
    def P(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); out.write(s + "\n"); out.flush()
    A, B = E.pairs(0); ne = A != B; A, B = A[ne], B[ne]
    if mode == "null":
        while True:
            Bs = rng.permutation(B)
            if True: break
        k = A != Bs; A, B = A[k], Bs[k]
    true = None
    if mode == "control":
        seq = rng.permutation(N); A, B = Q.plant(rng, seq, 3, len(A)); true = np.argsort(seq)
    sc, al = climb(A, B, rng)
    msg = f"{mode} {seed}: {len(A)} pairs; best score after 12 starts {sc:+.1f}"
    if true is not None:
        ts = score_many(true[None, :], A, B)[0]
        # agreement up to shift and reflection: count of rune pairs with the same difference
        best_ag = 0
        for sign in (1, -1):
            for sh in range(N):
                best_ag = max(best_ag, int(((sign * al + sh) % N == true).sum()))
        msg += f"; true alphabet scores {ts:+.1f}; runes placed as in the true alphabet (best shift / reflection): {best_ag} of 29"
    P(msg + f"  [{time.time() - t0:.0f}s]")
