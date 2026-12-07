"""Word-level autokey.  If the key of a word is the plaintext of a neighbouring word (aligned at the word
start; lag 1..3 words before or after), then for the first m = min(length, key length) runes
    cipher = plain + key,  plain - key  or  key - plain     (mod 29)
with both 'plain' and 'key' being dictionary words of the right lengths.  For m >= 6 that almost never
holds by chance.  Count the pairs that have a dictionary solution; null: the same count on runes shuffled
inside the text (same lengths).  Controls: text enciphered that way from English.
Also end-aligned keys and keys read backwards.
Output: word_autokey.txt"""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK, agx_lib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Ly = CK.layout(); c0 = Ly["c"].astype(int); n = len(c0); w = Ly["w"]; sec = Ly["sec"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L); wsec = sec[first]
N = 29
from words2 import rune_spell, text_words
tok = []
for fn in ("data/texts/emerson_essays1.txt", "downloads/mabinogion/pg5160.txt"):
    fp = os.path.join(ROOT, fn)
    if os.path.exists(fp):
        for wd in text_words(fp):
            try:
                r = rune_spell(wd)
            except Exception:
                continue
            if len(r):
                tok.append(np.asarray(r, dtype=int))
D = {}
for t in tok:
    D.setdefault(len(t), set()).add(tuple(int(x) for x in t))
D = {l: np.array(sorted(v)) for l, v in D.items()}
POW = N ** np.arange(14, dtype=np.int64)
SHOW = None


def code(a):
    return (a.astype(np.int64) * POW[:a.shape[-1]]).sum(-1)


PRE = {}


def prefixes(l, m, end=False):
    k = (l, m, end)
    if k not in PRE:
        a = D[l][:, -m:] if end else D[l][:, :m]
        PRE[k] = np.unique(code(a))
    return PRE[k]


def count(c, lags=(1, 2, 3, -1, -2, -3), mmin=5, variants=("start", "end", "start, key backwards")):
    """returns dict (variant, m) -> [pairs, pairs with a solution, solutions]"""
    R = {}
    for lag in lags:
        for t in range(nw):
            s = t - lag
            if s < 0 or s >= nw or wsec[s] != wsec[t]:
                continue
            a = int(L[s]); b = int(L[t]); m = min(a, b)
            if m < mmin or a not in D or b not in D:
                continue
            X = c[first[t]:first[t] + b]
            for v in variants:
                end = v == "end"
                K = D[a][:, -m:] if end else D[a][:, :m]
                if v.endswith("backwards"):
                    K = D[a][:, ::-1][:, :m]
                Xm = X[-m:] if end else X[:m]
                A = prefixes(b, m, end)
                for op, P in (("c=p+k", (Xm - K) % N), ("c=p-k", (Xm + K) % N), ("c=k-p", (K - Xm) % N)):
                    hit = np.isin(code(P), A); h = int(hit.sum())
                    if h and m >= 6 and SHOW is not None:
                        for q in np.where(hit)[0][:3]:
                            SHOW.append((m, lag, t, v, op, "-".join(lp.LAT[x] for x in D[a][q]), "-".join(lp.LAT[x] for x in P[q])))
                    r = R.setdefault((v, op, min(m, 8)), [0, 0, 0]); r[0] += 1; r[1] += h > 0; r[2] += h
    return R


def report(Pr, tag, R, R0s):
    Pr(f"\n== {tag}")
    for key in sorted(R):
        r = R[key]; nul = np.array([x[key][2] for x in R0s]); nulp = np.array([x[key][1] for x in R0s])
        z = (r[2] - nul.mean()) / max(nul.std(), np.sqrt(max(nul.mean(), 1e-9)), 0.5)
        Pr(f"   aligned at the {key[0]:22s} {key[1]}  first {key[2]}{'+' if key[2] == 8 else ' '} runes: {r[0]:5d} pairs, {r[1]:4d} with a solution (shuffled {nulp.mean():.1f}), solutions {r[2]:6d} (shuffled {nul.mean():.1f} +- {nul.std():.1f})  z {z:+.1f}")


if __name__ == "__main__":
    out = open(os.path.join(ROOT, "word_autokey.txt"), "w", encoding="utf-8")

    def Pr(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); out.write(s + "\n"); out.flush()

    rng = np.random.default_rng(4)
    Pr("dictionary words by length:", {l: len(D[l]) for l in sorted(D) if l <= 14})
    nulls = [count(rng.permutation(c0)) for _ in range(8)]
    SHOW = []
    report(Pr, "the text (sections 7-15)", count(c0), nulls)
    for r in sorted(SHOW, key=lambda r: -r[0])[:40]:
        Pr(f"      first {r[0]} runes, word {r[2]} with the word {r[1]:+d} away as key ({r[3]}, {r[4]}): key {r[5]}  plain {r[6]}")
    SHOW = None
    # control: plaintext from English tokens; key of word t = plaintext of word t-1 (start aligned, continuing with the word's own plaintext)
    by = {}
    for t in tok:
        by.setdefault(len(t), []).append(np.asarray(t))
    for lagc, opc in ((1, "+"), (-2, "-")):
        p = np.zeros(n, int)
        for t in range(nw):
            l = int(L[t]); cand = by.get(l) or by[max(q for q in by if q <= l)]
            p[first[t]:first[t] + l] = np.resize(cand[rng.integers(len(cand))], l)
        x = np.zeros(n, int)
        for t in range(nw):
            s = t - lagc; l = int(L[t]); pt = p[first[t]:first[t] + l]
            if s < 0 or s >= nw:
                x[first[t]:first[t] + l] = pt; continue
            ks = p[first[s]:first[s] + int(L[s])]; key = np.r_[ks, pt][:l] if len(ks) < l else ks[:l]
            x[first[t]:first[t] + l] = (pt + key) % N if opc == "+" else (pt - key) % N
        report(Pr, f"control: key = plaintext of the word {abs(lagc)} {'before' if lagc > 0 else 'after'}, cipher = plain {opc} key", count(x, variants=("start",)), [{k: v for k, v in q.items()} for q in nulls])
