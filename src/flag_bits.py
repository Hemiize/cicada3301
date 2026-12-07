"""Is the sequence of word flags (index sum of the word even / odd; 2,896 bits) a KNOWN bit sequence or a coded message?
The flag behaves like a fair coin with no order, which is also what a number-theoretic or generator bit
sequence looks like.  If the encipherer took the mode of each word from such a sequence, the flags would
agree with it exactly.
A. groups of m bits (m = 2..8, every phase): chi-square of the group counts (a message in a fixed-width code).
B. agreement of the flags with bit sequences, every start 0..300, for the whole text and with a restart at
   every section:  library sequences (102 base functions; x mod 2, (x mod 29) mod 2, x mod 4 >= 2,
   x mod 3 == 0, rising / falling), Legendre symbols for every prime up to 3,400 (all phases),
   automatic sequences (Thue-Morse, Rudin-Shapiro, paperfolding, period doubling, Fibonacci word),
   Liouville, Moebius, bits of sqrt(2), sqrt(3), sqrt(5), golden ratio, pi, e.
C. OEIS: the first terms of every sequence (mod 2) against the flags at the start of the text and of each
   section, both polarities; longest run of agreement from the start.
Output: flag_bits.txt"""
import sys, os, gzip, math, time
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_a = sys.argv; sys.argv = ["x"]
import cumsum_key as CK
import expr3_word_sweep as X
sys.argv = _a
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out = open(os.path.join(ROOT, "flag_bits.txt"), "w", encoding="utf-8")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); out.write(s + "\n"); out.flush()
t0 = time.time()
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]; sec = Ly["sec"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L)
beta = (np.add.reduceat(c, first) % 2).astype(np.int8); wsec = sec[first]
SEC = [np.where(wsec == s)[0] for s in np.unique(wsec)]
psec = np.concatenate([np.arange(len(x)) for x in SEC])         # word number inside its section (sections are contiguous)
pm = 1 - 2 * beta.astype(np.int64)                               # +1 even, -1 odd
P(f"{nw} words; even-sum {int((beta == 0).sum())}; sections of {[len(x) for x in SEC]} words")

# A. groups
P("\nA. groups of m bits, chi-square of the group counts as z (flat = 0 ± 1):")
for m in range(2, 9):
    zs = []
    for ph in range(m):
        b = beta[ph:ph + (nw - ph) // m * m].reshape(-1, m); v = (b * (1 << np.arange(m))).sum(1); h = np.bincount(v, minlength=1 << m)
        e = len(v) / (1 << m); chi = ((h - e) ** 2 / e).sum(); df = (1 << m) - 1; zs.append((chi - df) / math.sqrt(2 * df))
    P(f"   m={m}: z by phase " + " ".join(f"{z:+.1f}" for z in zs))
# also: runs of bits per section (same test per section start is covered by phase)

# B. sequences
NOFF = 301; NEED = nw + NOFF + 5
best = []; nt = 0; allz = []
def test(name, b):
    """b: array of 0/1 of length >= NEED. agreement at every start, whole text and with section restarts"""
    global nt
    s = 1 - 2 * np.asarray(b[:NEED], dtype=np.int64)
    win = np.lib.stride_tricks.sliding_window_view(s, nw)[:NOFF]          # NOFF x nw
    z1 = (win @ pm) / math.sqrt(nw)
    z2 = (s[psec[None, :] + np.arange(NOFF)[:, None]] * pm[None, :]).sum(1) / math.sqrt(nw)
    for z, kind in ((z1, "whole text"), (z2, "restart per section")):
        k = int(np.abs(z).argmax()); best.append((abs(float(z[k])), name, kind, k, float(z[k]))); allz.append(np.abs(z).max())
    nt += 2 * NOFF
l1 = X.e.gen_level1()
for nm, v in l1.items():
    v = np.asarray(v[:NEED + 1]).astype(np.int64)
    if len(v) < NEED + 1: continue
    test(nm + " mod 2", v % 2); test("(" + nm + " mod 29) mod 2", (v % 29) % 2); test(nm + " mod 4 >= 2", (v % 4) // 2); test(nm + " mod 3 == 0", (v % 3 == 0).astype(int))
    test(nm + " rising", (np.diff(v) > 0).astype(int)); test("(" + nm + " mod 29) rising", (np.diff(v % 29) > 0).astype(int))
    test("(" + nm + " mod 29) >= 15", ((v % 29) >= 15).astype(int)); test(nm + " mod 8 >= 4", (v % 8) // 4)
P(f"\nB1. library: {len(l1)} functions x 8 readings  [{time.time() - t0:.0f}s]")
n = np.arange(NEED + 2)
def tm(x): return bin(int(x)).count("1") % 2
auto = {"Thue-Morse": np.array([tm(i) for i in n]), "Rudin-Shapiro": np.array([bin(int(i) & (int(i) >> 1)).count("1") % 2 for i in n]),
        "paperfolding": np.array([((int(i) // (int(i) & -int(i))) % 4 == 3) * 1 if i else 0 for i in n]),
        "period doubling": np.array([((int(i) & -int(i)).bit_length() - 1) % 2 if i else 0 for i in n]),
        "ruler function mod 2 (shifted)": np.array([((int(i + 1) & -int(i + 1)).bit_length()) % 2 for i in n])}
phi = (1 + 5 ** 0.5) / 2
auto["Fibonacci word"] = np.array([int(math.floor((i + 2) / phi) - math.floor((i + 1) / phi)) for i in n])
# Liouville, Moebius
M = NEED + 400; om = np.zeros(M + 1, int); mu = np.ones(M + 1, int); x = np.arange(M + 1); rem = x.copy()
for p in range(2, M + 1):
    if rem[p] == p and all(p % q for q in range(2, int(p ** 0.5) + 1)):
        k = p
        while k <= M:
            om[k::k] += 1; k *= p
        mu[p::p] *= -1; mu[p * p::p * p] = 0
auto["Liouville (Omega(n) odd), n from 1"] = om[1:] % 2; auto["Moebius = -1, n from 1"] = (mu[1:] == -1) * 1; auto["squarefree, n from 1"] = (mu[1:] != 0) * 1
def bits_of_root(k, nb):
    v = math.isqrt(k << (2 * nb)); s = bin(v)[2:]; return np.array([int(ch) for ch in s])
for k in (2, 3, 5, 6, 7, 29, 3301, 1033):
    auto[f"bits of sqrt({k})"] = bits_of_root(k, NEED + 20)
g = (math.isqrt(5 << (2 * (NEED + 20))) + (1 << (NEED + 20))) >> 1; auto["bits of the golden ratio"] = np.array([int(ch) for ch in bin(g)[2:]])
try:
    import mpmath
    mpmath.mp.prec = NEED + 100
    for nm, val in (("pi", mpmath.pi), ("e", mpmath.e), ("log 2", mpmath.log(2))):
        v = int(mpmath.floor(val * mpmath.mpf(2) ** (NEED + 20))); auto[f"bits of {nm}"] = np.array([int(ch) for ch in bin(v)[2:]])
except Exception as ex:
    P("   (no mpmath: bits of pi and e skipped)")
# decimal digits parity of pi etc. skipped
for nm, b in auto.items():
    if len(b) >= NEED: test(nm, b)
P(f"B2. automatic and arithmetic bit sequences: {len(auto)}  [{time.time() - t0:.0f}s]")
# Legendre symbols: period q, all phases, whole text and section restart
def sieve(m):
    s = np.ones(m + 1, bool); s[:2] = False
    for i in range(2, int(m ** 0.5) + 1):
        if s[i]: s[i * i::i] = False
    return np.where(s)[0]
legbest = []; nl = 0
idx_all = np.arange(nw)
for q in sieve(3400)[1:]:
    q = int(q); qr = np.zeros(q, np.int64); qr[(np.arange(1, q).astype(object) ** 2 % q).astype(int)] = 1; s = 2 * qr - 1; s[0] = 0
    for kind, ix in (("whole text", idx_all), ("restart per section", psec)):
        # agreement for every phase o: sum_t pm[t] * s[(ix[t] + o) mod q]  = correlation of the folded pm with s
        fold = np.bincount(ix % q, weights=pm, minlength=q)
        cor = np.array([np.dot(fold, np.roll(s, -o)) for o in range(q)]) if q < 400 else np.real(np.fft.ifft(np.conj(np.fft.fft(fold)) * np.fft.fft(s)))
        k = int(np.abs(cor).argmax()); legbest.append((abs(cor[k]) / math.sqrt(nw), q, kind, k)); nl += q
legbest.sort(reverse=True)
P(f"B3. Legendre symbols, {len(legbest) // 2} primes, {nl} phase tests: largest |z| " + "; ".join(f"{z:.1f} (mod {q}, {kind}, phase {k})" for z, q, kind, k in legbest[:5]) + f"  [{time.time() - t0:.0f}s]")
best.sort(reverse=True); az = np.array(allz)
P(f"B. {nt} agreement tests on library and automatic sequences: largest |z| per sequence mean {az.mean():.2f}; overall largest:")
for b in best[:8]: P(f"   |z| {b[0]:.1f}  {b[1]} ({b[2]}, start {b[3]}): agreement {50 + 50 * b[4] / math.sqrt(nw):.1f} %")
P(f"   a true match would give 100 % agreement = z {math.sqrt(nw):.0f}; chance largest for this many tests about {math.sqrt(2 * math.log(max(nt + nl, 2))):.1f}")

# C. OEIS prefixes
pth = os.path.join(ROOT, "downloads", "oeis_stripped", "stripped.gz")
starts = {"text start": 0}
for i, x in enumerate(SEC): starts[f"section {int(np.unique(wsec)[i])} start"] = int(x[0])
runs = []; ns = 0
if os.path.exists(pth):
    with gzip.open(pth, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line.startswith("A"): continue
            a = line.split(" ", 1); terms = [t for t in a[1].strip().strip(",").split(",") if t.lstrip("-").isdigit()]
            if len(terms) < 40: continue
            v = np.array([int(t) % 2 for t in terms], dtype=np.int8)
            if v.min() == v.max(): continue
            ns += 1
            for so in (0, 1, 2):
                vv = v[so:]
                for sn, st in starts.items():
                    seg = beta[st:st + len(vv)]; m = min(len(seg), len(vv))
                    if m < 30: continue
                    d = seg[:m] != vv[:m]
                    for pol in (0, 1):
                        dd = d if pol == 0 else ~d
                        run = int(np.argmax(dd)) if dd.any() else m
                        if run >= 22: runs.append((run, m, a[0], sn, so, pol, int(m - dd.sum())))
    runs.sort(reverse=True)
    P(f"\nC. OEIS: {ns} sequences with 40+ terms and both parities; {ns * 3 * len(starts) * 2} comparisons; expected longest run of agreement from the start by chance about {math.log2(ns * 3 * len(starts) * 2):.0f} bits")
    for r in runs[:10]: P(f"   run {r[0]} of {r[1]} terms: {r[2]} at {r[3]}, sequence offset {r[4]}, {'as is' if r[5] == 0 else 'inverted'}; agreement over all its terms {r[6]}/{r[1]}")
else:
    P("C. OEIS file missing")
