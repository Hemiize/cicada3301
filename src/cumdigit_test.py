"""Five key symbols per word from a running total of the text before the word.
A total S of everything before a word is new for every word and can be rebuilt by the reader from
the cipher text.  If the five places of the word were keyed by the base-29 digits of S (or of a
multiple of S), every (digit, place) pair would show a non-flat table 'digit value x rune' for ANY
tableau.  Earlier tests of running totals only used S mod 29 (the lowest digit) or S mod m.
Totals: sum of w(rune) over all cipher runes before the word, w = index, index + 1, prime, their
squares and cubes; running sum of squared word sums; running product of word sums and of rune
primes mod 29^5.  Scope: the section, sections 7-15, the whole book.  Multipliers 1, 3301, 1033, 29^2+1.
Each of the 5 digits against each of the 5 place classes: z of the chi-square.  Control: English
words keyed that way by the 'prime squared, whole book' total, random tableau, 10 % fillers."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from solved import S
from words2 import word_spans2
N = 29; M5 = N ** 5
PR = [int(x) for x in lp.PRIME]
rng = np.random.default_rng(4)
W = {"index": lambda r: r, "index + 1": lambda r: r + 1, "prime": lambda r: PR[r], "(index + 1)^2": lambda r: (r + 1) ** 2, "prime^2": lambda r: PR[r] ** 2,
     "(index + 1)^3": lambda r: (r + 1) ** 3, "prime^3": lambda r: PR[r] ** 3}
UNS = (7, 8, 9, 11, 12, 13, 14, 15)


def word_list(cipher_of):
    """words of the whole book in order: (section, runes of the word)."""
    out = []
    for k in range(18):
        c = cipher_of(k)
        for a, b in word_spans2(S[k]):
            out.append((k, [int(x) for x in c[a:b]]))
    return out


def totals(words):
    """dict name -> list of S before each word (Python ints)."""
    res = {}
    for scope in ("section", "sections 7-15", "whole book"):
        for wn, wf in W.items():
            tot = 0; last = None; vals = []
            for k, w in words:
                if scope == "section" and k != last:
                    tot = 0
                if scope == "sections 7-15" and k == 7 and last != 7:
                    tot = 0
                last = k; vals.append(tot); tot += sum(wf(r) for r in w)
            res[f"sum of {wn}, {scope}"] = vals
        for nm, f in (("sum of squared word prime sums", lambda t, w: t + sum(PR[r] for r in w) ** 2), ("product of word prime sums mod 29^5", lambda t, w: max(t, 1) * sum(PR[r] for r in w) % M5),
                      ("product of rune primes mod 29^5", lambda t, w: int(np.prod([PR[r] for r in w], dtype=object)) * max(t, 1) % M5),
                      ("sum of cubed word prime sums", lambda t, w: t + sum(PR[r] for r in w) ** 3)):
            tot = 0; last = None; vals = []
            for k, w in words:
                if (scope == "section" and k != last) or (scope == "sections 7-15" and k == 7 and last != 7):
                    tot = 0
                last = k; vals.append(tot); tot = f(tot, w)
            res[f"{nm}, {scope}"] = vals
    return res


def scan(words, tot, label):
    sel = [i for i, (k, w) in enumerate(words) if k in UNS]
    place_r = [[] for _ in range(5)]; place_w = [[] for _ in range(5)]
    for i in sel:
        for j, r in enumerate(words[i][1]):
            place_r[j % 5].append(r); place_w[j % 5].append(i)
    place_r = [np.array(x) for x in place_r]; place_w = [np.array(x) for x in place_w]
    rows = []
    for name, vals in tot.items():
        for mult in (1, 3301, 1033, 842):
            dg = np.array([[(v * mult // N ** d) % N for d in range(5)] for v in vals])
            for d in range(5):
                if len(np.unique(dg[sel, d])) < 10:
                    continue
                for j in range(5):
                    key = dg[place_w[j], d]; c = place_r[j]
                    t = np.bincount(key * N + c, minlength=N * N).reshape(N, N).astype(float)
                    e = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / t.sum()
                    with np.errstate(divide="ignore", invalid="ignore"):
                        x = np.where(e > 0, (t - e) ** 2 / e, 0).sum()
                    df = ((t.sum(1) > 0).sum() - 1) * ((t.sum(0) > 0).sum() - 1)
                    rows.append(((x - df) / np.sqrt(2 * df), name, mult, d, j))
    rows.sort(reverse=True)
    z = np.array([r[0] for r in rows])
    print(f"{label}: {len(rows)} tables (total x multiplier x digit x place); mean z {z.mean():+.2f}, sd {z.std():.2f}; largest:")
    zd = np.array([r[0] for r in rows if r[3] == r[4]]); zo = np.array([r[0] for r in rows if r[3] != r[4]])
    print(f"   digit = place: {len(zd)} tables, mean z {zd.mean():+.3f} (standard error {zd.std() / np.sqrt(len(zd)):.3f}); other pairs: {len(zo)} tables, mean z {zo.mean():+.3f}")
    for dd in range(5):
        print("   digit " + str(dd) + ": mean z by place " + " ".join(f"{np.mean([r[0] for r in rows if r[3] == dd and r[4] == jj] or [0]):+.2f}" for jj in range(5)))
    for r in rows[:8]:
        print(f"   z {r[0]:6.2f}  {r[1]}, multiplier {r[2]}, digit {r[3]}, place {r[4]}")
    return rows


real = word_list(lambda k: lp.idx(S[k]))
scan(real, totals(real), "real text")
# control
from fingerprint import prose_corpus
eng = prose_corpus("runes", "train")
ctl = []; p = 0; TAB = np.array([rng.permutation(N) for _ in range(N)]); tot = 0
for k, w in real:
    if k in UNS:
        out = []
        for j in range(len(w)):
            d = (tot // N ** (j % 5)) % N
            out.append(int(rng.integers(0, N)) if rng.random() < 0.10 else int(TAB[d, eng[p]])); p += 1
        w2 = out
    else:
        w2 = w
    ctl.append((k, w2)); tot += sum(PR[r] ** 2 for r in w2)
scan(ctl, totals(ctl), "control (digits of 'sum of prime^2, whole book', digit j at place j)")
