"""Key that comes back with a long period: runes of even-sum words (and of all words) grouped by
(counter mod m, place mod 5) for every m from 2 to 400; counters: word number, even-sum word
number, sentence number, line number, counted through the text or inside the section; also
(counter mod m) alone with one value per rune (rune number, rune number inside even-sum words).
Statistic: coincidences inside the classes, z against the flat rate; the largest of all m is
compared with the same scan on the text with the even-sum words permuted among slots of the same
length.  Control: English under a key of period 256 words x 5 places with scrambled alphabets."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
from words2 import text_words, plain_spell
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = 29
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]; sec = Ly["sec"]; cl = Ly["cl"]; ln = Ly["ln"]; j = Ly["j"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L); ws = np.add.reduceat(c, first); beta = ws % 2
def within(lab):
    _, ids = np.unique(lab, return_inverse=True); f = np.r_[0, np.flatnonzero(np.diff(ids)) + 1]; return np.arange(len(lab)) - f[ids]
wsec = sec[first]; evw = beta == 0; en = np.cumsum(evw) - 1
wcount = {"word number": np.arange(nw), "word number in the section": within(wsec), "even-sum word number": en, "even-sum word number in the section": en - en[np.r_[0, np.flatnonzero(np.diff(wsec)) + 1][np.unique(wsec, return_inverse=True)[1]]],
          "sentence number": np.unique(wsec * 10000 + cl[first], return_inverse=True)[1], "line number": np.unique(wsec * 10000 + ln[first], return_inverse=True)[1], "word number in the sentence": within(wsec * 10000 + cl[first])}
rev = evw[wi]
def kz(cls, x):
    cls = np.unique(cls, return_inverse=True)[1]; t = np.bincount(cls * N + x, minlength=(cls.max() + 1) * N).reshape(-1, N).astype(float); n = t.sum(1)
    co = (t * (t - 1)).sum() / 2; pr = (n * (n - 1)).sum() / 2
    return (co - pr / N) / np.sqrt(max(pr / N * (1 - 1 / N), 1e-9))
MS = list(range(2, 401))
def scan(cc, mask):
    out = {}
    x = cc[mask]; pl = (j[mask] % 5)
    for nm, C in wcount.items():
        cw = C[wi][mask]
        for m in MS: out[(nm, m, "x place mod 5")] = kz((cw % m) * 5 + pl, x)
    rn = np.arange(mask.sum())
    for m in MS: out[("rune number among these words", m, "one value per rune")] = kz(rn % m, x)
    return out
rng = np.random.default_rng(121)
def permuted():
    cc = c.copy(); idx = np.flatnonzero(evw)
    for l in np.unique(L[idx]):
        ix = idx[L[idx] == l]; p = rng.permutation(ix)
        for a, b in zip(ix, p): cc[first[a]:first[a] + l] = c[first[b]:first[b] + l]
    return cc
for label, mask in (("even-sum words", rev), ("all words", np.ones(len(c), bool))):
    real = scan(c, mask); top = sorted(real.items(), key=lambda t: -t[1])[:8]
    nm = [max(scan(permuted() if label.startswith("even") else rng.permutation(c), mask).values()) for _ in range(20)]
    print(f"{label}: {len(real)} class systems; largest z {top[0][1]:.2f}; null largest {np.mean(nm):.2f} ± {np.std(nm):.2f} (largest {max(nm):.2f})")
    for (a, m, kind), z in top: print(f"   z {z:+.2f}  {a} mod {m} {kind}")
    for m in (16, 32, 64, 128, 256): print(f"   mod {m}: " + "; ".join(f"{a} {real[(a, m, 'x place mod 5')]:+.1f}" for a in ("word number", "even-sum word number", "word number in the section")))
    sys.stdout.flush()
# control
E = [tuple(plain_spell(x)) for x in text_words(os.path.join(ROOT, "data", "texts", "emerson_essays1.txt"))[5000:40000]]; E = [x for x in E if x]
tabs = np.array([[rng.permutation(N) for _ in range(5)] for _ in range(256)]); cc = c.copy(); pos = 0; ei = 0
for k in range(nw):
    if evw[k]:
        while len(E[pos]) != L[k]: pos += 1
        cc[first[k]:first[k] + L[k]] = [tabs[ei % 256, t % 5][v] for t, v in enumerate(E[pos])]; pos += 1; ei += 1
ctl = scan(cc, rev); top = sorted(ctl.items(), key=lambda t: -t[1])[:3]
print("control (even-sum words replaced by English under 256 x 5 scrambled alphabets by even-sum word number): " + "; ".join(f"{a} mod {m}: z {z:+.1f}" for (a, m, kind), z in top))
