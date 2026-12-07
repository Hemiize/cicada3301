"""Keyword-mixed cipher alphabets, tested again on the EVEN-SUM words only.
Model: c = PI[ p + k ], PI one fixed scrambled alphabet, the key k free for every (word, place mod 5).
Two runes five apart in an even-sum word share k, so numbered by alpha = PI^-1 their difference is the
plaintext difference p_j - p_(j+5), which follows a known English table.  The first run (kw_alphabet_echo.py)
used all words, half of which carry no echo; on the even-sum words alone the test is at full strength.
Statistics per candidate alphabet, over the pairs with unequal runes (equal pairs say nothing about PI):
  LLR  = sum log(28 D[d]) under the English difference table D (also with every multiplier m of the
         alphabet, which covers decimated alphabets), and
  chi  = chi-square of the 28 non-zero differences (any plaintext numbering).
Null: the same with the second runes shuffled.  Controls: Emerson in as many pairs as the real text has,
enciphered with keyword alphabets from the list, fresh keys per word, with the dodge of doubles.
Output: kw_alphabet_even.txt"""
import sys, os, re, time
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from solved import S
from words2 import word_spans2, rune_spell
import kw_alphabet_echo as K
import hidden_alphabet_llr as H

N = 29
D = H.D.copy(); Dnz = D[1:] / D[1:].sum(); LDn = np.log(28 * Dnz)          # index d-1 for d = 1..28
# LM[m-1, d-1] = log-weight of difference d when the alphabet is multiplied by m
LM = np.array([[LDn[((m * d) % N) - 1] for d in range(1, N)] for m in range(1, N)])


def pairs(parity):
    A = []; B = []
    for k in range(7, 16):
        r = lp.idx(S[k])
        for a, b in word_spans2(S[k]):
            if sum(r[a:b]) % 2 != parity:
                continue
            for j in range(a, b - 5):
                A.append(r[j]); B.append(r[j + 5])
    return np.array(A), np.array(B)


def hist(ALPHA, A, B):
    out = np.zeros((len(ALPHA), 28))
    for s in range(0, len(ALPHA), 4000):
        al = ALPHA[s:s + 4000]; d = (al[:, A] - al[:, B]) % N
        out[s:s + 4000] = np.stack([(d == v).sum(1) for v in range(1, N)], 1)
    return out


def scores(h):
    ex = h.sum(1, keepdims=True) / 28
    chi = ((h - ex) ** 2 / ex).sum(1)
    llr = h @ LM.T                      # (M, 28 multipliers)
    return chi, llr


def plant(rng, pi, words, npairs):
    PA = []; PB = []; prev = -1
    for w in words:
        try:
            p = rune_spell(w)
        except Exception:
            continue
        kk = rng.integers(0, N, 5); c = []; clock = 0
        for q in p:
            y = int(pi[(q + kk[clock % 5]) % N])
            if y == prev and rng.random() < 0.81:
                clock += 1; y = int(pi[(q + kk[clock % 5]) % N])
            c.append(y); prev = y; clock += 1
        for jj in range(len(c) - 5):
            PA.append(c[jj]); PB.append(c[jj + 5])
        if len(PA) >= npairs:
            break
    return np.array(PA[:npairs]), np.array(PB[:npairs])


if __name__ == "__main__":
    t0 = time.time(); rng = np.random.default_rng(29)
    out = open(os.path.join(K.ROOT, "kw_alphabet_even.txt"), "w", encoding="utf-8")

    def P(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); out.write(s + "\n"); out.flush()

    words = []
    with open(os.path.join(K.ROOT, "downloads", "wordfreq", "count_1w.txt"), encoding="utf-8", errors="ignore") as f:
        for i, line in enumerate(f):
            if i >= 120000:
                break
            w = line.split()[0].upper()
            if w.isalpha():
                words.append(w)
    pth = os.path.join(K.ROOT, "data", "lp_translation.txt")
    lpw = re.findall(r"[A-Z]+", open(pth, encoding="utf-8", errors="ignore").read().upper()) if os.path.exists(pth) else []
    extra = ["CICADA", "INSTAR", "EMERGENCE", "PRIMES", "TOTIENT", "DIVINITY", "CIRCUMFERENCE", "FIRFUMFERENFE", "PILGRIM", "LIBERPRIMUS",
             "PRIMUS", "ENLIGHTENMENT", "PARABLE", "KOAN", "WISDOM", "WARNING", "WELCOME", "INTUS", "MOBIUS", "SHADOWS", "CONSUMPTION",
             "PRESERVATION", "ADHERENCE", "ANEND", "DEEPWEB", "GEMATRIA", "GEMATRIAPRIMUS", "THREETHREEZEROONE"]
    cand = K.candidates(extra + lpw + words)
    cand.setdefault(tuple(range(N)), "Gematria order itself"); cand.setdefault(tuple(range(N - 1, -1, -1)), "Gematria reversed")
    seqs = np.array(list(cand.keys()), dtype=np.int64); names = list(cand.values())
    ALPHA = np.argsort(seqs, axis=1)
    raw = open(os.path.join(K.ROOT, "data", "texts", "emerson_essays1.txt"), encoding="utf-8", errors="ignore").read()
    raw = raw[raw.find("*** START"):raw.find("*** END")].upper(); EW = re.findall(r"[A-Z]+", raw)
    for parity, nm in ((0, "even-sum"), (1, "odd-sum")):
        A, B = pairs(parity); ne = A != B
        A, B = A[ne], B[ne]
        P(f"\n== {nm} words: {len(A)} unequal pairs five apart; {len(seqs)} alphabets  [{time.time() - t0:.0f}s]")
        chi, llr = scores(hist(ALPHA, A, B))
        l1 = np.maximum(llr[:, 0], llr[:, 27])                       # alphabet as it is, forward or backward
        la = llr.max(1)
        o = np.argsort(-l1)
        P("  LLR, alphabet as written: mean %.1f, sd %.1f; largest: " % (l1.mean(), l1.std()) + "; ".join(f"{names[i]} {l1[i]:+.1f}" for i in o[:6]))
        o2 = np.argsort(-la)
        P("  LLR, any multiplier:      mean %.1f, sd %.1f; largest: " % (la.mean(), la.std()) + "; ".join(f"{names[i]} {la[i]:+.1f} (m={int(llr[i].argmax()) + 1})" for i in o2[:6]))
        o3 = np.argsort(-chi)
        P("  chi-square:               mean %.1f, sd %.1f; largest: " % (chi.mean(), chi.std()) + "; ".join(f"{names[i]} {chi[i]:.0f}" for i in o3[:6]))
        mx = []
        for t in range(4):
            cn, ln = scores(hist(ALPHA, A, rng.permutation(B)))
            mx.append((np.maximum(ln[:, 0], ln[:, 27]).max(), ln.max(), cn.max()))
        mx = np.array(mx)
        P(f"  second runes shuffled (4 times), largest: LLR as written {mx[:, 0].mean():+.1f} (max {mx[:, 0].max():+.1f}); any multiplier {mx[:, 1].mean():+.1f} (max {mx[:, 1].max():+.1f}); chi-square {mx[:, 2].mean():.0f} (max {mx[:, 2].max():.0f})  [{time.time() - t0:.0f}s]")
        if parity == 0:
            for t in range(6):
                j = int(rng.integers(len(seqs))); a0 = int(rng.integers(3000, len(EW) - 30000))
                PA, PB = plant(rng, seqs[j], EW[a0:], len(A) + 80)
                ne2 = PA != PB; PA, PB = PA[ne2][:len(A)], PB[ne2][:len(A)]
                cc, lc = scores(hist(ALPHA, PA, PB)); l1c = np.maximum(lc[:, 0], lc[:, 27])
                P(f"  control {t + 1} (planted {names[j]}): LLR {l1c[j]:+.1f}, rank {int((l1c > l1c[j]).sum()) + 1} of {len(seqs)}; with any multiplier rank {int((lc.max(1) > lc[j].max()).sum()) + 1}; chi-square {cc[j]:.0f}, rank {int((cc > cc[j]).sum()) + 1}  [{time.time() - t0:.0f}s]")
