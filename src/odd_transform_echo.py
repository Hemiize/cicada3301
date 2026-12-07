"""Are odd-sum words 'five-cycle words under one more step'?  Per-word transforms that would hide
an echo (equal runes five apart) are undone and the echo is counted again, separately for
even-sum and odd-sum words:
  differences of neighbouring runes; running sums; differences / sums of order two;
  rune minus s * place and rune minus s * place^2 (s = 1..28); rune times (place + 1)^-1;
  rune minus the first rune times place; alternating signs.
Rate of equal values five apart (and 4, 6 apart for the transforms that shift places) against
1/29; z from the binomial; the largest |z| is compared with the same scan on words whose runes
are shuffled inside each word.  Control: Emerson under five fresh alphabets per word, then every
second word replaced by its running sum."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
from words2 import text_words, plain_spell
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = 29; rng = np.random.default_rng(21)
Ly = CK.layout(); c0 = Ly["c"].astype(int); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L)
INV = np.array([0] + [pow(x, -1, N) for x in range(1, N)])


def transforms():
    T = {}
    T["as printed"] = lambda x: x
    T["differences"] = lambda x: np.diff(x) % N
    T["second differences"] = lambda x: np.diff(x, 2) % N
    T["running sums"] = lambda x: np.cumsum(x) % N
    T["running sums twice"] = lambda x: np.cumsum(np.cumsum(x)) % N
    T["alternating running sums"] = lambda x: np.cumsum(x * (-1) ** np.arange(len(x))) % N
    T["sums of neighbours"] = lambda x: (x[1:] + x[:-1]) % N
    T["minus first rune times place"] = lambda x: (x - x[0] * np.arange(len(x))) % N
    T["minus last rune times place"] = lambda x: (x - x[-1] * np.arange(len(x))) % N
    T["minus word sum times place"] = lambda x: (x - x.sum() * np.arange(len(x))) % N
    T["divided by (place + 1)"] = lambda x: (x * INV[(np.arange(len(x)) + 1) % N]) % N
    T["times (place + 1)"] = lambda x: (x * (np.arange(len(x)) + 1)) % N
    for s in range(1, N):
        T[f"minus {s} x place"] = (lambda s: lambda x: (x - s * np.arange(len(x))) % N)(s)
    for s in range(1, N):
        T[f"minus {s} x place squared"] = (lambda s: lambda x: (x - s * np.arange(len(x)) ** 2) % N)(s)
    for s in range(1, N):
        T[f"minus {s} x triangular number of place"] = (lambda s: lambda x: (x - s * (np.arange(len(x)) * (np.arange(len(x)) + 1) // 2)) % N)(s)
    return T


TR = transforms()


def scan(words, beta):
    out = {}
    for name, f in TR.items():
        for b in (0, 1):
            for d in (4, 5, 6):
                eq = 0; n = 0
                for x, bb in zip(words, beta):
                    if bb != b or len(x) < 6: continue
                    y = f(x)
                    if len(y) > d: eq += int((y[d:] == y[:-d]).sum()); n += len(y) - d
                out[(name, b, d)] = (eq, n, (eq - n / N) / np.sqrt(n / N * (1 - 1 / N)))
    return out


def report(words, beta, label, show=True):
    r = scan(words, beta)
    z = {k: v[2] for k, v in r.items()}
    if show:
        print(label)
        for name in ("as printed", "differences", "second differences", "running sums", "running sums twice", "alternating running sums", "sums of neighbours",
                     "minus first rune times place", "minus last rune times place", "minus word sum times place", "divided by (place + 1)", "times (place + 1)"):
            print(f"   {name:32s} " + "   ".join(f"{'even' if b == 0 else 'odd '} d{d}: {r[(name, b, d)][0]:3d}/{r[(name, b, d)][1]:4d} z {r[(name, b, d)][2]:+.1f}" for b in (0, 1) for d in (4, 5, 6)))
        for b in (0, 1):
            top = sorted(((v, k) for k, v in z.items() if k[1] == b and k[0] != "as printed"), reverse=True)[:4]
            print(f"   largest z, {'even' if b == 0 else 'odd'}-sum words: " + "; ".join(f"{k[0]} d{k[2]} {v:+.2f}" for v, k in top))
    return max(v for k, v in z.items() if k[1] == 1), max(v for k, v in z.items() if k[1] == 0 and k[0] != "as printed")


if __name__ == "__main__":
    words = [c0[first[k]:first[k] + L[k]] for k in range(nw)]
    beta = np.array([int(x.sum()) % 2 for x in words])
    mo, me = report(words, beta, "unread text")
    nul = []
    for _ in range(30):
        sw = [rng.permutation(x) for x in words]; nul.append(report(sw, beta, "", show=False))
    nul = np.array(nul)
    print(f"largest z over all transforms: odd-sum words {mo:+.2f} (runes shuffled inside words: {nul[:, 0].mean():.2f} +- {nul[:, 0].std():.2f}, largest {nul[:, 0].max():.2f}); even-sum words without 'as printed' {me:+.2f} (shuffled {nul[:, 1].mean():.2f} +- {nul[:, 1].std():.2f}, largest {nul[:, 1].max():.2f})")
    # control
    pt = [np.array(plain_spell(wd)) for wd in text_words(os.path.join(ROOT, "data", "texts", "emerson_essays1.txt"))[5000:5000 + 6000]]
    byL = {}
    for x in pt: byL.setdefault(len(x), []).append(x)
    cw = []; cb = []
    used = {l: 0 for l in byL}
    for k in range(nw):
        if L[k] not in byL: cw.append(words[k]); cb.append(beta[k]); continue
        x = byL[L[k]][used[L[k]] % len(byL[L[k]])]; used[L[k]] += 1
        al = [rng.permutation(N) for _ in range(5)]
        y = np.array([al[j % 5][v] for j, v in enumerate(x)])
        if k % 2: y = np.cumsum(y) % N
        cw.append(y); cb.append(k % 2)
    report(cw, np.array(cb), "control (Emerson, five fresh alphabets per word; 'odd' words stored as running sums)")
