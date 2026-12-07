"""Keyword-mixed alphabets used for BOTH plaintext and cipher (the classical mixed-alphabet Vigenere square),
and mixed plaintext alphabet with straight cipher alphabet, on the even-sum words.
kw_alphabet_even.py tested   c = PI[p + k]            (plaintext numbered in Gematria order, cipher mixed).
Here:   III:  a(c) = a(p) + k   (one mixed numbering a for both; two runes five apart share k, so
              a(c1) - a(c2) = a(p1) - a(p2), whose English table depends on a and is computed for each a)
        I:    c = a(p) + k      (plaintext mixed, cipher straight): the straight differences c1 - c2 then follow
              the English table of a(p1) - a(p2); tested for the keyword alphabets and, as a whole, by asking how
              flat the straight differences would be for random numberings a.
Null: second runes shuffled.  Controls: Emerson enciphered that way, as many pairs as the text has.
Output: quag_alphabets.txt"""
import sys, os, re, time
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_a = sys.argv; sys.argv = ["x"]
import lp
from words2 import rune_spell
import kw_alphabet_echo as K
import kw_alphabet_even as E
sys.argv = _a
N = 29
out = open(os.path.join(K.ROOT, "quag_alphabets.txt"), "w", encoding="utf-8")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); out.write(s + "\n"); out.flush()

raw = open(os.path.join(K.ROOT, "data", "texts", "emerson_essays1.txt"), encoding="utf-8", errors="ignore").read()
raw = raw[raw.find("*** START"):raw.find("*** END")].upper(); EW = re.findall(r"[A-Z]+", raw)
J = np.ones((N, N)) * 0.5                       # English joint table of runes five apart inside a word
ER = []
for x in EW:
    try: r = rune_spell(x)
    except Exception: continue
    ER.append(r)
    for j in range(len(r) - 5): J[r[j], r[j + 5]] += 1
np.fill_diagonal(J, 0); J /= J.sum()
ai, bi = np.where(~np.eye(N, dtype=bool)); Jw = J[ai, bi]

def tables(ALPHA):
    """English table of a(p1) - a(p2) for every numbering: (M, 28) for d = 1..28"""
    M = len(ALPHA); D = np.zeros((M, N))
    for s in range(0, M, 20000):
        al = ALPHA[s:s + 20000]; d = (al[:, ai] - al[:, bi]) % N
        D[s:s + len(al)] = np.bincount((np.arange(len(al))[:, None] * N + d).ravel(), weights=np.tile(Jw, len(al)), minlength=len(al) * N).reshape(len(al), N)
    return D[:, 1:]

def score3(ALPHA, LD, A, B):
    """type III: sum over pairs of log(28 D_a[a(A) - a(B)])"""
    M = len(ALPHA); sc = np.zeros(M)
    for s in range(0, M, 4000):
        al = ALPHA[s:s + 4000]; d = (al[:, A] - al[:, B]) % N
        sc[s:s + len(al)] = np.take_along_axis(LD[s:s + len(al)], d - 1, axis=1).sum(1)
    return sc

def score1(LD, A, B):
    """type I: straight differences against each numbering's table"""
    h = np.bincount((A - B) % N, minlength=N)[1:]
    return LD @ h

def plant(rng, seq, typ, npairs):
    """seq: the mixed alphabet as a sequence of runes; a = position in it"""
    a = np.argsort(seq); PA = []; PB = []; prev = -1
    st = int(rng.integers(0, len(ER) - 40000))
    for r in ER[st:]:
        kk = rng.integers(0, N, 5); cw = []; clock = 0
        for q in r:
            while True:
                x = (a[q] + kk[clock % 5]) % N; y = int(seq[x]) if typ == 3 else int(x)
                if y == prev and rng.random() < 0.81: clock += 1; continue
                break
            cw.append(y); prev = y; clock += 1
        for j in range(len(cw) - 5):
            if cw[j] != cw[j + 5]: PA.append(cw[j]); PB.append(cw[j + 5])
        if len(PA) >= npairs: break
    return np.array(PA[:npairs]), np.array(PB[:npairs])

if __name__ == "__main__":
    t0 = time.time(); rng = np.random.default_rng(31)
    words = []
    with open(os.path.join(K.ROOT, "downloads", "wordfreq", "count_1w.txt"), encoding="utf-8", errors="ignore") as f:
        for i, line in enumerate(f):
            if i >= 120000: break
            w = line.split()[0].upper()
            if w.isalpha(): words.append(w)
    pth = os.path.join(K.ROOT, "data", "lp_translation.txt")
    lpw = re.findall(r"[A-Z]+", open(pth, encoding="utf-8", errors="ignore").read().upper()) if os.path.exists(pth) else []
    extra = ["CICADA", "INSTAR", "EMERGENCE", "PRIMES", "TOTIENT", "DIVINITY", "CIRCUMFERENCE", "FIRFUMFERENFE", "PILGRIM", "LIBERPRIMUS", "PRIMUS", "ENLIGHTENMENT",
             "PARABLE", "KOAN", "WISDOM", "WARNING", "WELCOME", "INTUS", "MOBIUS", "SHADOWS", "CONSUMPTION", "PRESERVATION", "ADHERENCE", "ANEND", "DEEPWEB", "GEMATRIA", "GEMATRIAPRIMUS"]
    cand = K.candidates(extra + lpw + words)
    LATN = list(lp.LAT)
    cand.setdefault(tuple(LATN.index(x) for x in sorted(LATN)), "Latin alphabetical order")
    cand.setdefault(tuple([LATN.index(x) for x in sorted(x for x in LATN if len(x) == 1)] + [LATN.index(x) for x in sorted(x for x in LATN if len(x) > 1)]), "Latin alphabetical, digraphs last")
    seqs = np.array(list(cand.keys()), dtype=np.int64); names = list(cand.values()); ALPHA = np.argsort(seqs, axis=1)
    D = tables(ALPHA); LD = np.log(28 * D / D.sum(1, keepdims=True))
    P(f"{len(seqs)} alphabets; English tables built  [{time.time() - t0:.0f}s]")
    for parity, nm in ((0, "even-sum"), (1, "odd-sum")):
        A, B = E.pairs(parity); ne = A != B; A, B = A[ne], B[ne]
        P(f"\n== {nm} words, {len(A)} unequal pairs five apart")
        for typ in (3, 1):
            sc = score3(ALPHA, LD, A, B) if typ == 3 else score1(LD, A, B)
            o = np.argsort(-sc)[:6]
            mx = []
            for t in range(4):
                Bs = rng.permutation(B); k = Bs != A
                s2 = score3(ALPHA, LD, A[k], Bs[k]) if typ == 3 else score1(LD, A[k], Bs[k]); mx.append(s2.max())
            P(f"  type {'III (one mixed alphabet for plaintext and cipher)' if typ == 3 else 'I (plaintext mixed, cipher in Gematria order)'}: mean {sc.mean():+.1f}, sd {sc.std():.1f}; largest " + "; ".join(f"{names[i]} {sc[i]:+.1f}" for i in o) + f"; second runes shuffled, largest {np.mean(mx):+.1f} (max {np.max(mx):+.1f})  [{time.time() - t0:.0f}s]")
            if parity == 0:
                for t in range(5):
                    j = int(rng.integers(len(seqs))); PA, PB = plant(rng, seqs[j], typ, len(A))
                    sp = score3(ALPHA, LD, PA, PB) if typ == 3 else score1(LD, PA, PB)
                    P(f"     control (planted {names[j]}): {sp[j]:+.1f}, rank {int((sp > sp[j]).sum()) + 1} of {len(seqs)}")
    # type I as a whole: how flat would the straight differences be for a random numbering of the plaintext?
    A, B = E.pairs(0); ne = A != B; A, B = A[ne], B[ne]; h = np.bincount((A - B) % N, minlength=N)[1:]; chi_obs = ((h - h.mean()) ** 2 / h.mean()).sum()
    RA = np.array([rng.permutation(N) for _ in range(4000)]); DR = tables(RA); DR /= DR.sum(1, keepdims=True)
    chis = []
    for t in range(4000):
        hh = rng.multinomial(len(A), DR[t]); chis.append(((hh - hh.mean()) ** 2 / hh.mean()).sum())
    chis = np.array(chis)
    P(f"\n== type I for ANY plaintext numbering: chi-square of the 28 straight non-zero differences. Text {chi_obs:.1f}; English under a random plaintext numbering {chis.mean():.1f} ± {chis.std():.1f}; share of numberings as flat as the text or flatter {np.mean(chis <= chi_obs):.4f}; flat data 27 ± 7.3")
