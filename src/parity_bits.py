"""Would the parity of a rune's index survive the encipherment?  Then the cipher's sequence of parity bits
would be the plaintext's.  Compare: share of odd-index runes, and the 3-bit and 4-bit patterns of
consecutive parity bits inside words, for the unread text, for English in rune spelling and for random runes.
Output: parity_bits.txt"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, cumsum_key as CK, agx_lib
Ly = CK.layout(); c = Ly["c"].astype(int); n = len(c); w = Ly["w"]
wi = w - w[0]
tok = agx_lib.english_tokens()
eng = np.concatenate(tok); ew = np.concatenate([np.full(len(t), k) for k, t in enumerate(tok)])
print(f"share of odd-index runes: unread text {np.mean(c % 2):.4f}; English in rune spelling {np.mean(eng % 2):.4f}; flat 14/29 = {14/29:.4f}")
def grams(x, wid, k):
    b = x % 2; m = len(x) - k + 1
    ok = wid[:m] == wid[k - 1:]
    v = sum(b[j:j + m] << (k - 1 - j) for j in range(k))
    cnt = np.bincount(v[ok], minlength=1 << k).astype(float)
    return cnt
for k in (2, 3, 4):
    a = grams(c, wi, k); e = grams(eng, ew, k)
    # expectation for independent bits with the text's own odd share
    def chi_indep(cnt):
        p = None
        tot = cnt.sum(); bits = np.array([[(v >> (k - 1 - j)) & 1 for j in range(k)] for v in range(1 << k)])
        p1 = (cnt[:, None] * bits).sum() / (tot * k)
        ex = tot * np.prod(np.where(bits == 1, p1, 1 - p1), axis=1)
        return ((cnt - ex) ** 2 / ex).sum()
    print(f"{k} consecutive parity bits inside words: chi-square against independent bits: unread {chi_indep(a):.1f}, English (same number of patterns) {chi_indep(e) * a.sum() / e.sum():.1f}  (df {(1 << k) - 2})")
