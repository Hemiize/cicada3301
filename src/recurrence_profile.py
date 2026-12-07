"""Sharper version of recurrence_filter.py for order 1 and 2: instead of asking whether the counts of
t[i] = c[i] - a c[i-1] - b c[i-2] are non-flat, ask whether they follow the ENGLISH profile of the same
expression (any constant shift, both signs).  Log-likelihood ratio against flat, largest over 58 settings,
for all 841 coefficient sets; whole text and each section.  Null: random runes with the doubles deficit.
Control: Emerson under a recurrence key with the skip rule.  Output: recurrence_profile.txt"""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import cumsum_key as CK, agx_lib
import recurrence_filter as R

N = 29
V = np.arange(N)
eng_all = np.concatenate(agx_lib.english_tokens())


def t(x, a, b):
    return (x[2:] - a * x[1:-1] - b * x[:-2]) % N


# log profile tables: LOGQ[a, b, setting, value]
LOGQ = np.zeros((N, N, 2 * N, N))
for a in range(N):
    for b in range(N):
        q = (np.bincount(t(eng_all, a, b), minlength=N) + 1.0); q /= q.sum()
        lq = np.log(N * q)
        k = 0
        for sg in (1, -1):
            for d in range(N):
                LOGQ[a, b, k] = lq[(sg * (V - d)) % N]; k += 1


def scan(x):
    """largest LLR over settings for every (a, b); returns 29 x 29 array"""
    out = np.zeros((N, N))
    for a in range(N):
        for b in range(N):
            cnt = np.bincount(t(x, a, b), minlength=N)
            out[a, b] = (LOGQ[a, b] @ cnt).max()
    out[0, 0] = 0; out[1, 0] = 0            # rune counts and the doubles deficit: known
    return out


if __name__ == "__main__":
    out = open(os.path.join(os.path.dirname(__file__), "..", "recurrence_profile.txt"), "w", encoding="utf-8")

    def P(*a):
        s = " ".join(str(x) for x in a); print(s); out.write(s + "\n"); out.flush()

    Ly = CK.layout(); c = Ly["c"].astype(int); sec = Ly["sec"]
    rng = np.random.default_rng(5)
    units = [("whole text", c)] + [(f"section {s}", c[sec == s]) for s in np.unique(sec) if (sec == s).sum() > 100]
    for name, x in units:
        r = scan(x); i = np.unravel_index(r.argmax(), r.shape)
        nl = np.array([scan(R.null_text(len(x))).max() for _ in range(40)])
        cz = []
        for k in range(3):
            s = int(rng.integers(0, len(eng_all) - len(x)))
            a, b = int(rng.integers(1, N)), int(rng.integers(1, N))
            ct = R.planted(eng_all[s:s + len(x)], (a, b))
            rc = scan(ct); cz.append((round(float(rc[a, b]), 1), tuple(int(v) for v in np.unravel_index(rc.argmax(), rc.shape)) == (a, b)))
        P(f"{name} ({len(x)} runes): largest LLR {r.max():.1f} at a={int(i[0])}, b={int(i[1])}; random texts {nl.mean():.1f} +- {nl.std():.1f} "
          f"(max {nl.max():.1f}); share >= real {(nl >= r.max()).mean():.2f}; controls (LLR at the true set, found?) {cz}")
