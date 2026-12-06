"""Gematria sums of the cipher text: are the sums of words, clauses, lines, pages prime (or
reversible primes) more often than for shuffled runes?  Also: is any residue of the word sum
(prime values and rune numbers, mod 29 and other moduli) preferred?"""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
rng = np.random.default_rng(6)
PR = np.array(lp.PRIME)
LIM = 400000
sieve = np.ones(LIM, bool); sieve[:2] = False
for i in range(2, int(LIM ** 0.5) + 1):
    if sieve[i]: sieve[i * i::i] = False
def units(k):
    """returns rune array and unit ids for word, clause, line, page"""
    c = []; ids = {u: [] for u in ("word", "clause", "line", "page")}
    w = cl = ln = pg = 0; inword = False
    for ch in S[k]:
        if ch in lp.RUNE_IDX:
            inword = True; c.append(lp.RUNE_IDX[ch])
            ids["word"].append(w); ids["clause"].append(cl); ids["line"].append(ln); ids["page"].append(pg)
        elif ch == chr(10): ln += 1
        elif ch == "%": pg += 1
        elif ch == "/": pass
        else:
            if inword: w += 1; inword = False
            if ch == ".": cl += 1
    return np.array(c), {u: np.array(v) for u, v in ids.items()}
def rev(n): return int(str(n)[::-1])
def stats(groups, c):
    out = {}
    for u, (ids, nun) in groups.items():
        s = np.bincount(ids, weights=PR[c], minlength=nun).astype(int); s = s[s > 0]
        out[u + " prime"] = sieve[s].mean()
        out[u + " emirp"] = np.mean([sieve[x] and sieve[rev(x)] for x in s])
    return out
for label, secs in (("unsolved 7-15", range(7, 16)), ("solved cipher text", [0, 1, 3, 5, 16])):
    cs = []; groups = {u: [[], 0] for u in ("word", "clause", "line", "page")}
    base = 0
    for k in secs:
        c, ids = units(k); cs.append(c)
        for u in groups:
            groups[u][0].append(ids[u] + groups[u][1]); groups[u][1] += ids[u].max() + 1
    c = np.concatenate(cs); groups = {u: (np.concatenate(v[0]), v[1]) for u, v in groups.items()}
    real = stats(groups, c)
    sh = [stats(groups, rng.permutation(c)) for _ in range(300)]
    print(label)
    for key in real:
        v = np.array([x[key] for x in sh])
        print(f"   {key:14s}: {100 * real[key]:5.1f} %   shuffled {100 * v.mean():5.1f} +- {100 * v.std():.1f}   z {(real[key] - v.mean()) / max(v.std(), 1e-9):+.2f}   ({groups[key.split()[0]][1]} units)")
    if label.startswith("unsolved"):
        ids, nun = groups["word"]; L = np.bincount(ids, minlength=nun)
        worst = []
        for wname, wts in (("prime sum", PR), ("rune-number sum", np.arange(29)), ("rune-number+1 sum", np.arange(29) + 1)):
            s = np.bincount(ids, weights=wts[c], minlength=nun).astype(int)
            for m in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 28, 29, 30, 31):
                for Lsel, sel in (("all words", L > 0), ("words of 2+", L >= 2), ("words of 4+", L >= 4)):
                    h = np.bincount(s[sel] % m, minlength=m); e = sel.sum() / m
                    chi = ((h - e) ** 2 / e).sum()
                    # null by shuffling
                    nul = []
                    for _ in range(60):
                        cc = rng.permutation(c); ss = np.bincount(ids, weights=wts[cc], minlength=nun).astype(int)
                        hh = np.bincount(ss[sel] % m, minlength=m); nul.append(((hh - e) ** 2 / e).sum())
                    nul = np.array(nul); worst.append(((chi - nul.mean()) / nul.std(), wname, m, Lsel))
        worst.sort(reverse=True)
        print("   word sums by residue, largest z of", len(worst), ":", "; ".join(f"{z:+.2f} {a} mod {m} ({l})" for z, a, m, l in worst[:4]))
