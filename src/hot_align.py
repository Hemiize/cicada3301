"""Are the alphabets of the hot stretches shifted copies of one hidden alphabet?
Model: c = tau(p) + k(stretch, place) mod 29, tau an unknown fixed scramble.  Then shifting every
unit (stretch, place) back by its k turns all hot text into one simple substitution, and the
pooled rune counts become as uneven as English (index of coincidence about 6.5 % against 3.45 %).
Search: the shift of every unit by coordinate ascent on the sum of squares of the pooled counts
(30 restarts); also with a reflection allowed (c = k - tau(p)).
Two versions: one tau for all places, and one tau per place (units of the same place only).
Null: the runes of every unit relabelled by its own random permutation (keeps the counts in the
unit, breaks any additive relation), same search.  Control: English enciphered that way."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
from words2 import text_words, plain_spell
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = 29
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L); ws = np.add.reduceat(c, first); beta = ws % 2
HOT = [(93, 113), (283, 297), (389, 408), (779, 794), (849, 858), (1158, 1179), (1539, 1552), (1692, 1706), (1937, 1956), (2120, 2135), (2349, 2372), (2779, 2790), (2873, 2888)]
rng = np.random.default_rng(111)
def units_from(words_by_stretch):
    H = []; lab = []
    for s, words in enumerate(words_by_stretch):
        for j in range(5):
            v = [x[t] for x in words for t in range(j, len(x), 5)]
            if len(v) >= 3: H.append(np.bincount(v, minlength=N).astype(float)); lab.append((s, j))
    return np.array(H), lab
def search(H, reflect=False, restarts=30):
    n = len(H); best = (-1, None)
    R = np.array([[np.roll(h, -k) for k in range(N)] for h in H])                  # R[u, k, r] = h_u[r + k]
    if reflect:
        Rr = np.array([[np.roll(h[::-1], -k) for k in range(N)] for h in H]); R = np.concatenate([R, Rr], axis=1)
    for _ in range(restarts):
        k = rng.integers(0, R.shape[1], n); tot = R[np.arange(n), k].sum(0)
        for sweep in range(40):
            changed = False
            for u in rng.permutation(n):
                rest = tot - R[u, k[u]]; sc = ((rest[None, :] + R[u]) ** 2).sum(1); kb = int(sc.argmax())
                if kb != k[u]: tot = rest + R[u, kb]; k[u] = kb; changed = True
            if not changed: break
        v = (tot ** 2).sum()
        if v > best[0]: best = (v, k.copy())
    tot = H.sum(); return best[0], (best[0] - tot) / (tot * (tot - 1)), best[1]
def relabel(H): return np.array([h[rng.permutation(N)] for h in H])
def report(label, H, lab, groups):
    for reflect in (False, True):
        out = []; nul = []
        for g in groups:
            ix = [i for i, (s, j) in enumerate(lab) if g is None or j == g]
            if len(ix) < 3: continue
            out.append(search(H[ix], reflect)[0]); nul.append([search(relabel(H[ix]), reflect, restarts=12)[0] for _ in range(40)])
        v = sum(out); nn = np.sum(nul, axis=0)
        print(f"{label}, {'shift or reflection' if reflect else 'shift only'}: sum of squares {v:.0f}; relabelled units {nn.mean():.0f} ± {nn.std():.0f} (largest {nn.max():.0f}); z {(v - nn.mean()) / nn.std():+.2f}")
        sys.stdout.flush()
real_words = [[tuple(int(v) for v in c[first[k]:first[k] + L[k]]) for k in range(a, b + 1) if beta[k] == 0] for a, b in HOT]
H, lab = units_from(real_words); print(f"{len(H)} units (stretch, place), {int(H.sum())} runes")
report("real text, one hidden alphabet for all places", H, lab, [None])
report("real text, one hidden alphabet per place", H, lab, [0, 1, 2, 3, 4])
# control: English with the same word lengths
E = [tuple(plain_spell(x)) for x in text_words(os.path.join(ROOT, "data", "texts", "emerson_essays1.txt"))[30000:60000]]; E = [x for x in E if x][::2]
tau = rng.permutation(N); pos = 0; ctl = []
for words in real_words:
    out = []; ks = rng.integers(0, N, 5)
    for x in words:
        while len(E[pos]) != len(x): pos += 1
        out.append(tuple(int((tau[v] + ks[t % 5]) % N) for t, v in enumerate(E[pos]))); pos += 1
    ctl.append(out); pos += 300
Hc, labc = units_from(ctl)
report("control (English, same word lengths, one hidden alphabet, a shift per stretch and place)", Hc, labc, [None])
report("control, searched per place", Hc, labc, [0, 1, 2, 3, 4])
# control 2: one scramble per place
taus = [rng.permutation(N) for _ in range(5)]; pos = 0; ctl = []
for words in real_words:
    out = []; ks = rng.integers(0, N, 5)
    for x in words:
        while len(E[pos]) != len(x): pos += 1
        out.append(tuple(int((taus[t % 5][v] + ks[t % 5]) % N) for t, v in enumerate(E[pos]))); pos += 1
    ctl.append(out); pos += 300
Hc, labc = units_from(ctl)
report("control 2 (English, one hidden alphabet per place)", Hc, labc, [0, 1, 2, 3, 4])
