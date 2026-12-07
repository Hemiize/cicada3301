"""Keyword-mixed cipher alphabets tested on the five-apart pairs inside words.
Model: c = PI[ sigma(p) + k ], PI a fixed scrambled alphabet, the key k free for every (word, place mod 5).
Runes five apart in a word share k, so in the numbering alpha = PI^-1 their difference is the plaintext
difference sigma(p_j) - sigma(p_(j+5)), which is far from flat for English.  With the true alpha the
chi-square of the 28 non-zero differences averages 89 (47-124 in 40 simulated texts, forward dodge included),
with a wrong one 27-31.  The statistic does not change when the mixed alphabet is rotated or decimated.
Candidates: alphabet = keyword (repeats dropped) + the remaining runes in Gematria order (forward or
backward), and the same written under the keyword and read off by columns in alphabetical order of the
keyword runes.  Keywords: the 120,000 most frequent English words, every word of the solved pages, in rune
and in letter spelling.
Second statistic for sigma = Gematria order: log-likelihood of the differences under English."""
import sys, os, re, time
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from solved import S
from words2 import word_spans2, rune_spell, plain_spell
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
N = 29


def pairs():
    A = []; B = []
    for k in range(7, 16):
        r = lp.idx(S[k])
        for a, b in word_spans2(S[k]):
            for j in range(a, b - 5):
                A.append(r[j]); B.append(r[j + 5])
    return np.array(A), np.array(B)


def mixed(key, backward=False):
    seen = []
    for x in key:
        if x not in seen:
            seen.append(x)
    rest = [x for x in (range(N - 1, -1, -1) if backward else range(N)) if x not in seen]
    return seen + rest, len(seen)


def columnar(seq, ncol):
    order = sorted(range(ncol), key=lambda i: seq[i])
    return [seq[j] for i in order for j in range(i, N, ncol)]


def candidates(words):
    out = {}
    for w in words:
        for sp in (rune_spell, plain_spell):
            try:
                key = sp(w)
            except Exception:
                continue
            if len(set(key)) < 3:
                continue
            for bw in (False, True):
                seq, nk = mixed(key, bw)
                out.setdefault(tuple(seq), f"{w} {'backward' if bw else 'forward'}")
                if 3 <= nk <= 14:
                    out.setdefault(tuple(columnar(seq, nk)), f"{w} {'backward' if bw else 'forward'} columnar")
    return out


def chi_all(ALPHA, A, B):
    """ALPHA: (M, 29) positions; returns chi-square of the non-zero differences for every candidate"""
    res = np.zeros(len(ALPHA))
    for s in range(0, len(ALPHA), 4000):
        al = ALPHA[s:s + 4000]; d = (al[:, A] - al[:, B]) % N
        h = np.stack([(d == v).sum(1) for v in range(1, N)], 1).astype(float); ex = h.sum(1, keepdims=True) / 28
        res[s:s + 4000] = ((h - ex) ** 2 / ex).sum(1)
    return res


if __name__ == "__main__":
    t0 = time.time(); rng = np.random.default_rng(23)
    A, B = pairs()
    words = []
    with open(os.path.join(ROOT, "downloads", "wordfreq", "count_1w.txt"), encoding="utf-8", errors="ignore") as f:
        for i, line in enumerate(f):
            if i >= 120000:
                break
            w = line.split()[0].upper()
            if w.isalpha():
                words.append(w)
    lpw = re.findall(r"[A-Z]+", open(os.path.join(ROOT, "data", "lp_translation.txt"), encoding="utf-8", errors="ignore").read().upper()) if os.path.exists(os.path.join(ROOT, "data", "lp_translation.txt")) else []
    extra = ["CICADA", "INSTAR", "EMERGENCE", "PRIMES", "TOTIENT", "DIVINITY", "CIRCUMFERENCE", "FIRFUMFERENFE", "PILGRIM", "LIBERPRIMUS", "PRIMUS", "ENLIGHTENMENT", "PARABLE", "KOAN", "WISDOM", "WARNING", "WELCOME", "INTUS", "MOBIUS", "SHADOWS", "CONSUMPTION", "PRESERVATION", "ADHERENCE", "ANEND", "DEEPWEB", "GEMATRIA", "GEMATRIAPRIMUS", "THREETHREEZEROONE"]
    cand = candidates(extra + lpw + words)
    seqs = np.array(list(cand.keys()), dtype=np.int64); names = list(cand.values())
    ALPHA = np.argsort(seqs, axis=1)
    print(f"{len(A)} pairs five apart inside words; {len(words)} + {len(set(lpw))} + {len(extra)} keywords -> {len(seqs)} distinct mixed alphabets  [{time.time() - t0:.0f}s]", flush=True)
    x = chi_all(ALPHA, A, B); o = np.argsort(-x)
    print(f"real pages: chi-square mean {x.mean():.1f}, sd {x.std():.1f}; largest: " + "; ".join(f"{names[i]} {x[i]:.0f}" for i in o[:8]), flush=True)
    # null: the same candidates on pairs whose second rune is shuffled
    xn = chi_all(ALPHA, A, rng.permutation(B)); print(f"null (second runes shuffled): mean {xn.mean():.1f}, sd {xn.std():.1f}, largest {xn.max():.0f}", flush=True)
    # control: planted text with a keyword alphabet from the list
    from fingerprint import prose_corpus
    raw = open(os.path.join(ROOT, "data", "texts", "emerson_essays1.txt"), encoding="utf-8", errors="ignore").read()
    raw = raw[raw.find("*** START"):raw.find("*** END")].upper(); ew = re.findall(r"[A-Z]+", raw)[2000:2000 + 2896]
    j = names.index("CIRCUMFERENCE forward") if "CIRCUMFERENCE forward" in names else 0
    pi = seqs[j]; PA = []; PB = []; prev = -1
    for w in ew:
        try:
            p = rune_spell(w)
        except Exception:
            continue
        kk = rng.integers(0, N, 5); c = []; clock = 0
        for q in p:
            y = int(pi[(q + kk[clock % 5]) % N])
            if y == prev:
                clock += 1; y = int(pi[(q + kk[clock % 5]) % N])
            c.append(y); prev = y; clock += 1
        for jj in range(len(c) - 5):
            PA.append(c[jj]); PB.append(c[jj + 5])
    xc = chi_all(ALPHA, np.array(PA), np.array(PB)); oc = np.argsort(-xc)
    print(f"control (planted: {names[j]}, fresh keys per word, forward dodge): rank of the true alphabet {int(np.flatnonzero(oc == j)[0]) + 1} of {len(seqs)}, chi-square {xc[j]:.0f}; best others: " + "; ".join(f"{names[i]} {xc[i]:.0f}" for i in oc[:4]))
    print(f"[{time.time() - t0:.0f}s]")
