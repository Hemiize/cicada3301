"""Generative check: which encipher models reproduce the fingerprint of sections 7-15?
Fingerprint: five-apart echo in even / odd words; echo at d = 2,3,4,6; share of even-sum words at lengths
1, 2, 3, 4, 5, 6+; flat rune counts (chi2, 28 df); doubles; lag-1 correlation of word lengths (all words and
even-sum words only); same-place sharing z between nearby even-sum words and between odd-sum words
(k = 1..6, permutation null 100x).
Models (plaintext: Emerson + Mabinogion tokens, plain spelling; 2,896 words; 'A' = five substitution
alphabets by place mod 5, restarting at each word, shared within 25 % of stretches of 10 A-words;
'B' = a fresh random alphabet per rune; the doubles rule redraws a rune that equals the previous rune
with probability 0.81 before the parity is checked):
  M0  no flag: each word A or B by coin
  M1  flag: A first; if the A result is odd, B redrawn until odd (English word order)
  M1x M1 with the words in shuffled order
  M2  flag by coin: A re-keyed (fresh alphabets) until even, B redrawn until odd
  M3W retry with nulls, real words: A; if odd, write a random odd null word (English length) and retry
      the same word with the next key
  M3S the same with segments of the letter stream (lengths drawn from the English token distribution)
  M6  self-keyed by-product: alphabet index (place * S) mod 10 from ten alphabets, S = the word's own sum
      (encipherer picks a consistent class; words with no consistent class are re-spelt = skipped)"""
import sys, os; sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, lp, cumsum_key as CK
from words2 import text_words, plain_spell
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L)
real_words = [c[first[i]:first[i] + L[i]] for i in range(nw)]
rng = np.random.default_rng(37)
toks = []
for pth in ("data/texts/emerson_essays1.txt", "downloads/mabinogion/pg5160.txt"):
    toks += [np.array(plain_spell(x)) for x in text_words(pth)]
toks = [x for x in toks if 0 < len(x) <= 14]
tok_len = np.array([len(x) for x in toks]); stream = np.concatenate(toks)
NW = 2896

def fingerprint(words):
    Lw = np.array([len(x) for x in words]); S = np.array([x.sum() for x in words]); b = S % 2
    def echo(sel, d):
        e = n = 0
        for x, s in zip(words, sel):
            if s and len(x) > d: e += int((x[d:] == x[:-d]).sum()); n += len(x) - d
        return 100 * e / max(n, 1)
    f = {}
    f["e5 even"] = echo(b == 0, 5); f["e5 odd"] = echo(b == 1, 5)
    for d in (2, 3, 4, 6): f[f"e{d} all"] = echo(np.ones(len(words), bool), d)
    for lo, hi in ((1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 99)):
        s = (Lw >= lo) & (Lw <= hi); f[f"even@{lo}" if lo == hi else f"even@{lo}+"] = (b[s] == 0).mean()
    allr = np.concatenate(words); h = np.bincount(allr, minlength=29); e = len(allr) / 29
    f["chi2"] = ((h - e) ** 2 / e).sum()
    f["dbl%"] = 100 * np.mean(allr[1:] == allr[:-1])
    f["r all"] = np.corrcoef(Lw[:-1], Lw[1:])[0, 1]; Le = Lw[b == 0]; f["r even"] = np.corrcoef(Le[:-1], Le[1:])[0, 1]
    for cls, nm in ((0, "share z even"), (1, "share z odd")):
        idx = np.flatnonzero(b == cls); Ls = Lw[idx]; X = np.full((len(idx), 15), -1)
        for k, i in enumerate(idx): X[k, :min(len(words[i]), 15)] = words[i][:15]
        def st(Y):
            e = 0
            for g in range(1, 7):
                a, bb = Y[:-g], Y[g:]; e += int(((a == bb) & (a != -1) & (bb != -1)).sum())
            return e
        r = st(X); nl = []
        grp = [np.flatnonzero(Ls == l) for l in np.unique(Ls)]
        for _ in range(100):
            Z = X.copy()
            for ix in grp: Z[ix] = X[rng.permutation(ix)]
            nl.append(st(Z))
        f[nm] = (r - np.mean(nl)) / np.std(nl)
    return f

def new_alph(n=5): return np.array([rng.permutation(29) for _ in range(n)])
class KeyStream:
    """A-alphabets: shared within 25 % of stretches of 10 A-words, fresh per word elsewhere"""
    def __init__(self): self.left = 0; self.shared = False; self.A = new_alph()
    def get(self):
        if self.left == 0:
            self.left = 10; self.shared = rng.random() < 0.25; self.A = new_alph()
        self.left -= 1
        return self.A if self.shared else new_alph()
def dbl_rule(y, prev):
    y = y.copy()
    for j in range(len(y)):
        p = prev if j == 0 else y[j - 1]
        if y[j] == p and rng.random() < 0.81:
            y[j] = (y[j] + rng.integers(1, 29)) % 29
    return y
def encA(p, A, prev): return dbl_rule(A[np.arange(len(p)) % 5, p], prev)
def encB(p, prev): return dbl_rule(rng.integers(0, 29, len(p)), prev)
def plain_words(shuffle=False):
    s0 = rng.integers(0, len(toks) - NW - 10); ws = toks[s0:s0 + NW]
    if shuffle: ws = [ws[i] for i in rng.permutation(len(ws))]
    return ws
def eng_len(): return int(tok_len[rng.integers(len(tok_len))])

def M0():
    ks = KeyStream(); out = []; prev = -1
    for p in plain_words():
        y = encA(p, ks.get(), prev) if rng.random() < .5 else encB(p, prev); out.append(y); prev = y[-1]
    return out
def M1(shuffle=False):
    ks = KeyStream(); out = []; prev = -1
    for p in plain_words(shuffle):
        y = encA(p, ks.get(), prev)
        if y.sum() % 2:
            while True:
                y = encB(p, prev)
                if y.sum() % 2: break
        out.append(y); prev = y[-1]
    return out
def M2():
    ks = KeyStream(); out = []; prev = -1
    for p in plain_words():
        if rng.random() < .5:
            A = ks.get()
            while True:
                y = encA(p, A, prev)
                if y.sum() % 2 == 0: break
                A = new_alph()
        else:
            while True:
                y = encB(p, prev)
                if y.sum() % 2: break
        out.append(y); prev = y[-1]
    return out
def M3(seg=False):
    ks = KeyStream(); out = []; prev = -1
    s0 = rng.integers(0, len(toks) - NW - 10); ti = s0; sp = int(np.sum(tok_len[:s0]))
    while len(out) < NW:
        if seg:
            l = eng_len(); p = stream[sp:sp + l]
        else:
            p = toks[ti]
        while len(out) < NW:
            y = encA(p, ks.get(), prev)
            if y.sum() % 2 == 0: out.append(y); prev = y[-1]; break
            while True:
                z = encB(np.zeros(eng_len(), int), prev)
                if z.sum() % 2: break
            out.append(z); prev = z[-1]
        if seg: sp += len(p)
        else: ti += 1
    return out
def M6():
    out = []; prev = -1; left = 0
    for p in plain_words():
        if left == 0: T = np.array([rng.permutation(29) for _ in range(10)]); left = 10
        left -= 1
        cands = []
        for r in range(10):
            y = T[(np.arange(len(p)) * r) % 10, p]
            if y.sum() % 10 == r: cands.append(y)
        if not cands: continue
        y = cands[rng.integers(len(cands))]; out.append(y); prev = y[-1]
    return out

MODELS = {"M0": M0, "M1": M1, "M1x": lambda: M1(True), "M2": M2, "M3W": lambda: M3(False), "M3S": lambda: M3(True), "M6": M6}
real = fingerprint(real_words)
keys = list(real)
print("stat           real   " + "  ".join(f"{m:>13s}" for m in MODELS))
rows = {k: [] for k in keys}
for m, fn in MODELS.items():
    fs = [fingerprint(fn()) for _ in range(6)]
    for k in keys: rows[k].append((np.mean([f[k] for f in fs]), np.std([f[k] for f in fs])))
    print(f"   done {m}", file=sys.stderr)
for k in keys:
    print(f"{k:12s} {real[k]:7.3f}  " + "  ".join(f"{mu:7.3f}±{sd:5.3f}" for mu, sd in rows[k]))
