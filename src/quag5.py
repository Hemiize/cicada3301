"""Is the five-apart relation inside words an added key in a MIXED rune order?
If the cipher adds a key that repeats every 5 runes inside a word, but counts in a secret
rune order s, the pairs (c_j, c_(j+5)) follow the English pair histogram in that order:
  type III  s(c) = s(p) + k   ->  s(c') - s(c) = s(p') - s(p)
  type II   s(c) = p + k      ->  s(c') - s(c) = p' - p
  type I    c = s(p) + k      ->  c' - c = s(p') - s(p)
The order s is searched by hill climbing (swap two runes, restarts).  Because 29 free
places always fit something, the gain is compared with (a) the same search on texts with the
runes shuffled inside every word and (b) planted controls (English words, fresh 5-rune key
per word in a random secret order, 10 % nulls)."""
import sys, os, time
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
from words2 import word_spans2, text_words, rune_spell
N = 29; LAM = 0.5; G = 5
rng = np.random.default_rng(9)
EWall = [np.array(rune_spell(w)) for w in text_words(os.path.join(os.path.dirname(__file__), "..", "data", "texts", "emerson_essays1.txt"))]
EWall = [w for w in EWall if len(w)]


def pairs(ws):
    C = np.zeros((N, N))
    for w in ws:
        if len(w) > G:
            np.add.at(C, (w[:-G], w[G:]), 1)
    np.fill_diagonal(C, 0)
    return C


CE = pairs(EWall) + 0.05; np.fill_diagonal(CE, 0); CE /= CE.sum()      # equal runes left out: they score the same in every order
QN = np.array([CE[np.arange(N), (np.arange(N) + d) % N].sum() for d in range(N)])      # English differences, normal order
AR = np.arange(N)


def score(s, CC, typ):
    D = (s[None, :] - s[:, None]) % N                     # D[a, b] = s(b) - s(a)
    if typ == "III":
        q = np.bincount(D.ravel(), weights=CE.ravel(), minlength=N)
        return float((CC * np.log(LAM * N * q[D] + 1 - LAM)).sum())
    if typ == "II":
        return float((CC * np.log(LAM * N * QN[D] + 1 - LAM)).sum())
    q = np.bincount(D.ravel(), weights=CE.ravel(), minlength=N)
    D0 = (AR[None, :] - AR[:, None]) % N
    return float((CC * np.log(LAM * N * q[D0] + 1 - LAM)).sum())


def climb(CC, typ, restarts=6):
    best = (-1e9, None)
    for r in range(restarts):
        s = rng.permutation(N); cur = score(s, CC, typ)
        improved = True
        while improved:
            improved = False
            for a in rng.permutation(N):
                for b in range(N):
                    if a == b:
                        continue
                    s[a], s[b] = s[b], s[a]
                    v = score(s, CC, typ)
                    if v > cur + 1e-9:
                        cur = v; improved = True
                    else:
                        s[a], s[b] = s[b], s[a]
        if cur > best[0]:
            best = (cur, s.copy())
    return best


def planted(typ, nulls=0.10):
    s = rng.permutation(N); inv = np.argsort(s)
    start = rng.integers(0, len(EWall) - 2896); out = []
    for w in EWall[start:start + 2896]:
        w2 = []
        for x in w:
            while rng.random() < nulls:
                w2.append(-1)
            w2.append(x)
        w = np.array(w2); k = rng.integers(0, N, 5)[np.arange(len(w)) % 5]; wz = np.where(w < 0, 0, w)
        if typ == "III":
            c = inv[(s[wz] + k) % N]
        elif typ == "II":
            c = inv[(wz + k) % N]
        else:
            c = (s[wz] + k) % N
        out.append(np.where(w < 0, rng.integers(0, N, len(w)), c))
    return out


if __name__ == "__main__":
    t0 = time.time()
    words = []
    for k in range(7, 16):
        c = np.array(lp.idx(S[k])); words += [c[a:b] for a, b in word_spans2(S[k])]
    for typ in ("III", "II", "I"):
        CC = pairs(words)
        real = climb(CC, typ)[0]
        flat = score(AR.copy(), CC, typ)
        sh = [climb(pairs([rng.permutation(w) for w in words]), typ, restarts=4)[0] for _ in range(40)]
        pl = [climb(pairs(planted(typ)), typ, restarts=4)[0] for _ in range(10)]
        print(f"type {typ}: best order found {real:.1f} (normal order {flat:.1f}); runes shuffled inside words: mean {np.mean(sh):.1f}, 95 % {np.quantile(sh, .95):.1f}, max {np.max(sh):.1f}; "
              f"planted controls: {', '.join(f'{x:.1f}' for x in pl)}  [{time.time() - t0:.0f}s]")
        sys.stdout.flush()
