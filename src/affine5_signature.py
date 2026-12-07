"""Affine keys with period five inside the word, decided against a dictionary without a key search.
An affine map c = a*p + b (mod 29) passes equal runes as equal runes and, with the multiplier a changing
from word to word, leaves every other difference flat - the shape the echo has.
  I1  one multiplier per word, five shifts:   c[i] = a*p[i] + b[i mod 5]
      the differences five apart are a*(p[i+5]-p[i]): their ratios do not depend on the key.
  I2  five multipliers, one shift per word:   c[i] = a[i mod 5]*p[i] + b
      for the right b the ratios (c[i+5]-b)/(c[i]-b) equal p[i+5]/p[i]; all 29 values of b are tried.
  I3  one multiplier per word, one shift per place (no period): c[i] = a*p[i] + b[i] is not testable.
  I4  multiplier and shift per place, period five: only words of 11+ runes carry a key-free relation
      (c[i+10]-c[i])/(c[i+5]-c[i]); counted for completeness.
Words of 9+ runes (I4: 11+).  A word counts when at least one dictionary word has its signature.
Null: the runes of the text shuffled.  Control: every second word an English word enciphered by the family.
Output: affine5_signature.txt"""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from lag_signature import build_dictionary, L, first, nw, c0, N, ROOT

INV = np.zeros(N, int)
for a in range(1, N):
    INV[a] = pow(a, N - 2, N)


def sig1(W):
    """W: words x length.  differences five apart, scaled so that the first non-zero one is 1"""
    d = (W[:, 5:] - W[:, :-5]) % N
    nz = d != 0; has = nz.any(1); f = np.argmax(nz, 1); s = INV[d[np.arange(len(d)), f]]
    out = (d * s[:, None]) % N
    return out, has


def sig2(W, b):
    y = (W - b) % N; u = y[:, :-5]; v = y[:, 5:]
    r = (v * INV[u]) % N
    r = np.where((u == 0) & (v == 0), 29, np.where(u == 0, 30, np.where(v == 0, 31, r)))
    return r


def sig4(W):
    a = (W[:, 5:-5] - W[:, :-10]) % N; b = (W[:, 10:] - W[:, :-10]) % N
    r = (b * INV[a]) % N
    return np.where((a == 0) & (b == 0), 29, np.where(a == 0, 30, r))


def key(M):
    return [m.tobytes() for m in np.ascontiguousarray(M.astype(np.int8))]


def test(c, D, names, Pr, tag, show=0):
    Pr(f"\n== {tag}")
    res = {}
    for fam in ("I1", "I2", "I4"):
        tot = 0; hit = 0; ex = 0.0; shown = []
        for l in sorted(D):
            if l < (11 if fam == "I4" else 9):
                continue
            idx = np.where(L == l)[0]
            if not len(idx):
                continue
            W = np.stack([c[first[idx] + j] for j in range(l)], 1); Dl = D[l]
            if fam == "I1":
                sd, hd = sig1(Dl); S = {}
                for k_, r in zip(key(sd[hd]), Dl[hd]):
                    S.setdefault(k_, r)
                sw, hw = sig1(W); kw = key(sw)
                for t, k_, h in zip(idx, kw, hw):
                    if not h:
                        continue
                    tot += 1
                    if k_ in S:
                        hit += 1; shown.append((t, S[k_]))
                ex += hw.sum() * min(1.0, len(S) / 29.0 ** (l - 6))
            elif fam == "I2":
                sd = sig2(Dl, 0); S = {}
                for k_, r in zip(key(sd), Dl):
                    S.setdefault(k_, r)
                got = np.zeros(len(idx), bool)
                for b in range(N):
                    for q, k_ in enumerate(key(sig2(W, b))):
                        if k_ in S and not got[q]:
                            got[q] = True; shown.append((idx[q], S[k_]))
                tot += len(idx); hit += got.sum()
            else:
                sd = sig4(Dl); S = {}
                for k_, r in zip(key(sd), Dl):
                    S.setdefault(k_, r)
                for t, k_ in zip(idx, key(sig4(W))):
                    tot += 1
                    if k_ in S:
                        hit += 1; shown.append((t, S[k_]))
        res[fam] = (tot, hit)
        Pr(f"   {fam}: {tot} words tested, {hit} with a dictionary word of the same signature")
        for t, r in shown[:show]:
            Pr(f"         word {t} ({L[t]} runes) {'-'.join(lp.LAT[v] for v in c[first[t]:first[t] + L[t]])} ~ {names[tuple(int(v) for v in r)]}")
    return res


if __name__ == "__main__":
    out = open(os.path.join(ROOT, "affine5_signature.txt"), "w", encoding="utf-8")

    def Pr(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); out.write(s + "\n"); out.flush()

    rng = np.random.default_rng(31)
    D, names = build_dictionary()
    Pr("dictionary words by rune length:", {l: len(D[l]) for l in sorted(D) if l >= 9})
    test(c0, D, names, Pr, "the text (sections 7-15)", show=6)
    for k in range(3):
        test(rng.permutation(c0), D, names, Pr, f"runes shuffled ({k + 1})")
    for fam in ("I1", "I2", "I4"):
        x = rng.permutation(c0)
        for t in range(0, nw, 2):
            l = int(L[t])
            if l < 9 or l not in D:
                continue
            p = D[l][rng.integers(len(D[l]))]; j = np.arange(l) % 5
            if fam == "I1":
                y = (rng.integers(1, N) * p + rng.integers(0, N, 5)[j]) % N
            elif fam == "I2":
                y = (rng.integers(1, N, 5)[j] * p + rng.integers(0, N)) % N
            else:
                y = (rng.integers(1, N, 5)[j] * p + rng.integers(0, N, 5)[j]) % N
            x[first[t]:first[t] + l] = y
        r = test(x, D, names, Pr, f"control for {fam}: every second word of 9+ runes is a dictionary word under this family")
    out.close()
