"""Cipher-autokey model: c_i = c_(i-1) + p_i + s_i with a key s independent of the text.
Then the difference histogram is the convolution of the plaintext rune frequencies f
with the key-value distribution P.  Which P gives the observed histogram (zero 0.66 %,
everything else flat)?  If P has clearly negative entries the model is impossible."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
from attacks import solved_plain_runes
from fingerprint import english_corpus

N = 29
C = [np.array(lp.idx(S[k])) for k in range(7, 16)]
obs = np.zeros(N)
for c in C:
    obs += np.bincount((c[1:] - c[:-1]) % N, minlength=N)
target_flat = np.full(N, (1 - obs[0] / obs.sum()) / (N - 1)); target_flat[0] = obs[0] / obs.sum()
target_obs = obs / obs.sum()
for label, pl in (("solved LP plaintext", np.array(solved_plain_runes())), ("Emerson", np.array(english_corpus(60000)))):
    f = np.bincount(pl, minlength=N) / len(pl)
    for sign, sname in ((1, "d = p + s"), (-1, "d = s - p")):
        ff = f if sign == 1 else f[(-np.arange(N)) % N]
        F = np.fft.fft(ff)
        print(f"\n{label}, {sname}: smallest |f^| = {np.abs(F[1:]).min():.3f}")
        for tname, t in (("idealised (flat except zero)", target_flat), ("observed histogram", target_obs)):
            P = np.real(np.fft.ifft(np.fft.fft(t) / F))
            print(f"  {tname}: min P = {P.min():+.4f}, max P = {P.max():.4f}, negative mass = {-P[P < 0].sum():.4f}")
            print("   P x 29:", " ".join(f"{v * 29:+.2f}" for v in P))
print("\nrunes:", " ".join(lp.LAT))
