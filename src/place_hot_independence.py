"""Is a hot stretch hot at all places at once?  In sliding windows of W even-sum words the
agreeing pairs are counted per place (0, 1, 2, 3+).  If a stretch shares its whole key, windows
rich in agreements at place 0 are also rich at places 1 and 2: the window counts correlate.
If every place had its own key stream that stands still now and then, the counts would each be
over-dispersed but not correlated.  Measured: variance ratio of the window counts per place
(against permuted even-sum words) and the correlations between places; then the same for two
planted models on the real word lengths (Emerson letters in the even-sum slots):
  model 1  13 stretches of 10 even-sum words under one key (five alphabets), fresh keys elsewhere
  model 2  every place has its own alphabet stream; each stream keeps its alphabet for a
           geometric number of words (mean chosen to give the same total excess)."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
from words2 import text_words, plain_spell
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = 29; rng = np.random.default_rng(71); M = 5; PAD = -1; W = 8
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L); ws = np.add.reduceat(c, first); beta = ws % 2
ev = np.flatnonzero(beta == 0); Ls = L[ev]; ne = len(ev)
groups = [np.flatnonzero(Ls == l) for l in np.unique(Ls)]


def mat(words):
    X = np.full((len(words), M), PAD)
    for k, x in enumerate(words): X[k, :min(len(x), M)] = x[:M]
    return X


def wincounts(Y):
    """per place: agreeing pairs in every window of W consecutive words (sliding)."""
    out = np.zeros((M, len(Y) - W + 1))
    for g in range(1, W):
        e = ((Y[:-g] == Y[g:]) & (Y[:-g] != PAD)).astype(float)       # n-g x M
        cs = np.vstack([np.zeros(M), np.cumsum(e, 0)])
        i = np.arange(len(Y) - W + 1); out += (cs[i + W - g] - cs[i]).T
    return out


def summary(Y):
    A = wincounts(Y); A3 = np.vstack([A[0], A[1], A[2], A[3] + A[4]])
    var = A3.var(1); mean = A3.mean(1); C = np.corrcoef(A3)
    return np.r_[mean, var, C[0, 1], C[0, 2], C[1, 2], C[0, 3], C[1, 3], C[2, 3], np.corrcoef(A3[0], A3[1] + A3[2] + A3[3])[0, 1]]


NAMES = ["mean p0", "mean p1", "mean p2", "mean p3+", "var p0", "var p1", "var p2", "var p3+", "corr 0-1", "corr 0-2", "corr 1-2", "corr 0-3+", "corr 1-3+", "corr 2-3+", "corr 0-rest"]


def perm(Y):
    p = np.arange(len(Y))
    for g in groups: p[g] = g[rng.permutation(len(g))]
    return Y[p]


def report(Y, label, R=300):
    real = summary(Y); nul = np.array([summary(perm(Y)) for _ in range(R)])
    z = (real - nul.mean(0)) / nul.std(0)
    print(label)
    print("   " + "   ".join(f"{n} {v:.3f} (perm {m:.3f}, z {zz:+.1f})" for n, v, m, zz in zip(NAMES[4:], real[4:], nul.mean(0)[4:], z[4:])))
    return real, z


if __name__ == "__main__":
    words = [c[first[k]:first[k] + L[k]] for k in ev]
    report(mat(words), "unread text, even-sum words, windows of 8")
    pt = [np.array(plain_spell(wd)) for wd in text_words(os.path.join(ROOT, "data", "texts", "emerson_essays1.txt"))[5000:60000]]
    byL = {}
    for x in pt: byL.setdefault(len(x), []).append(x)

    def plain(seed):
        r = np.random.default_rng(seed); used = {l: int(r.integers(0, 50)) for l in byL}; out = []
        for l in Ls:
            ll = l if l in byL else max(byL)
            out.append(byL[ll][used[ll] % len(byL[ll])][:l]); used[ll] += 1
        return out
    # in natural order the same-length queue breaks the text order; take a contiguous passage instead and cut to the lengths
    def passage(seed):
        r = np.random.default_rng(seed); s = int(r.integers(0, len(pt) - 2 * ne - 5)); return pt[s:s + 2 * ne:2]
    for model in (1, 2):
        Z = []
        for rep in range(12):
            P = passage(100 + rep); r = np.random.default_rng(200 + rep); cw = []
            if model == 1:
                starts = set()
                hot = np.zeros(ne, int)
                for i, s in enumerate(sorted(r.choice(ne - 12, 13, replace=False))): hot[s:s + 10] = i + 1
                keys = {i: [r.permutation(N) for _ in range(5)] for i in range(1, 14)}
                for k, x in enumerate(P):
                    al = keys[hot[k]] if hot[k] else [r.permutation(N) for _ in range(5)]
                    cw.append(np.array([al[j % 5][v] for j, v in enumerate(x)]))
            else:
                cur = [r.permutation(N) for _ in range(5)]
                for k, x in enumerate(P):
                    for j in range(5):
                        if r.random() > 0.20: cur[j] = r.permutation(N)      # the alphabet of a place survives to the next word with probability 0.2
                    cw.append(np.array([cur[j % 5][v] for j, v in enumerate(x)]))
            Y = mat(cw); Lp = np.array([len(x) for x in cw]); gsave = groups
            groups = [np.flatnonzero(Lp == l) for l in np.unique(Lp)]
            real = summary(Y); nul = np.array([summary(perm(Y)) for _ in range(60)]); Z.append(np.r_[(real - nul.mean(0)) / nul.std(0), real[:4] / nul.mean(0)[:4]]); groups = gsave
        Z = np.array(Z)
        print(f"model {model} ({'13 stretches of 10 words under one key' if model == 1 else 'one sticky alphabet stream per place'}), 12 plants: z of each measure, mean +- sd")
        print("   " + "   ".join(f"{n} {Z[:, 4 + i].mean():+.1f} +- {Z[:, 4 + i].std():.1f}" for i, n in enumerate(NAMES[4:])))
        print("   ratio of mean window counts to permuted, places 0, 1, 2, 3+: " + " ".join(f"{Z[:, 15 + i].mean():.2f}" for i in range(4)))
    real = summary(mat(words)); nul = np.array([summary(perm(mat(words))) for _ in range(200)])
    print("unread text: ratio of mean window counts to permuted, places 0, 1, 2, 3+: " + " ".join(f"{real[i] / nul.mean(0)[i]:.2f}" for i in range(4)))
