"""Which plaintext event could a double stand for?  A double c_i = c_(i+1) as the image of a
fixed relation between two neighbouring plaintext runes:  p_(i+1) = a * p_i + b  (mod 29).
a = 0: one fixed rune (the EA idea, tested by others); a = 1: a fixed difference (a cipher
working on plaintext steps); a = 28: a fixed sum; all 841 relations.
For each relation: rate inside words and across word breaks in English (letter and rune
spelling), and the place of the second rune in its word, against the unread text
(63 of 10,060 inside words, 23 of 2,895 across breaks, places 1.. : 12 21 7 8 6 5 4)."""
import sys, os, re
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
sys.stdout.reconfigure(encoding="utf-8")
from words2 import rune_spell, plain_spell
N = 29
OBS_IN, N_IN, OBS_AC, N_AC = 63, 10060, 23, 2895
OBS_POS = np.array([23, 12, 21, 7, 8, 6, 5, 4], float)      # place 0 = first rune of a word (double across the break)
ROOT = os.path.dirname(os.path.dirname(__file__))


def tables(words, f):
    """counts[place, x, y] of neighbouring runes (x, y), place of y in its word (0 = across a break), capped at 7."""
    T = np.zeros((8, N, N))
    prev = None
    for w in words:
        r = list(f(w))
        if not r: continue
        if prev is not None: T[0, prev, r[0]] += 1
        for i in range(1, len(r)): T[min(i, 7), r[i - 1], r[i]] += 1
        prev = r[-1]
    return T


def scan(name, T):
    tot_in = T[1:].sum(); tot_ac = T[0].sum(); out = []
    x = np.arange(N)
    for a in range(N):
        for b in range(N):
            y = (a * x + b) % N
            pos = T[:, x, y].sum(1)                      # events by place
            r_in = pos[1:].sum() / tot_in; r_ac = pos[0] / tot_ac
            e_in = r_in * N_IN; e_ac = r_ac * N_AC
            # Poisson deviance of the two rates, and chi-square of the in-word place profile given the total
            dev = 0
            for o, e in ((OBS_IN, e_in), (OBS_AC, e_ac)):
                e = max(e, 1e-9); dev += 2 * (o * np.log(o / e) - (o - e))
            if pos[1:].sum() > 0:
                # places inside words: expected share by place needs the unread text's own number of pairs per place; use the shares of the English events scaled
                sh = pos[1:] / pos[1:].sum(); e = sh * OBS_IN; m = e > 0
                chi = (((OBS_POS[1:][m] - e[m]) ** 2) / e[m]).sum() + OBS_POS[1:][~m].sum() * 10
            else:
                chi = 999
            out.append((dev + chi, a, b, 100 * r_in, 100 * r_ac, dev, chi, np.round(100 * pos[1:] / max(pos[1:].sum(), 1)).astype(int)))
    out.sort(key=lambda t: t[0])
    print(f"{name}: best relations p' = a p + b (misfit = deviance of the two rates + chi-square of the places, 6 df)")
    for t in out[:6]:
        print(f"   a={t[1]:2d} b={t[2]:2d}: inside words {t[3]:.2f} % (unread 0.63), across breaks {t[4]:.2f} % (0.79), rate misfit {t[5]:.1f}, place misfit {t[6]:.1f}, places % {t[7]}")
    ok = sum(1 for t in out if t[5] < 6 and t[6] < 12.6)
    print(f"   relations that fit both rates (deviance < 6) and the places (chi-square < 12.6): {ok} of 841")
    return out


if __name__ == "__main__":
    import solved
    raw = open(os.path.join(ROOT, "data/texts/emerson_essays1.txt"), encoding="utf-8", errors="ignore").read().upper()
    em = re.findall(r"[A-Z]+", raw)[2000:62000]
    mb = re.findall(r"[A-Z]+", open(os.path.join(ROOT, "downloads/mabinogion/pg5160.txt"), encoding="utf-8", errors="ignore").read().upper())[3000:63000]
    res = solved.run(); rd = re.findall(r"[A-Z]+", " ".join(t for k, (nm, sk, t, cov) in sorted(res.items())).upper())
    print("unread places of the second rune, % of the in-word doubles:", np.round(100 * OBS_POS[1:] / OBS_POS[1:].sum()).astype(int))
    R = {}
    for nm, words in (("Emerson", em), ("Mabinogion", mb), ("read pages", rd)):
        for sp, f in (("letters", plain_spell), ("runes", rune_spell)):
            R[(nm, sp)] = scan(f"{nm}, {sp}", tables(words, f))
    # relations that fit in both large texts
    for sp in ("letters", "runes"):
        A = {(t[1], t[2]): t for t in R[("Emerson", sp)]}; B = {(t[1], t[2]): t for t in R[("Mabinogion", sp)]}
        both = sorted(((A[k][0] + B[k][0], k) for k in A), key=lambda t: t[0])[:5]
        print(f"{sp}: best in Emerson and Mabinogion together:", [(k, round(s, 1)) for s, k in both])
