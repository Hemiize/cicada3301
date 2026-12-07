"""Is there ANY hidden cipher alphabet in which runes five apart inside a word differ like English letters?
Model as in kw_alphabet_echo.py, but the alphabet is free: climb the numbering alpha (swaps, restarts) to make
the chi-square of the 28 non-zero differences alpha(c_j) - alpha(c_(j+5)) as large as possible.  A climb
over-fits, so the real pages are compared with (a) the same pairs with the second rune shuffled and
(b) planted texts (random hidden alphabet, fresh keys per word, forward dodge), climbed the same way."""
import sys, os, re, time
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kw_alphabet_echo as K
from words2 import rune_spell
N = 29


def chi(al, A, B):
    d = (al[A] - al[B]) % N
    h = np.bincount(d, minlength=N)[1:].astype(float); ex = h.sum() / 28
    return ((h - ex) ** 2 / ex).sum()


def climb(A, B, rng, restarts=12):
    best = 0.0; bal = None
    for r in range(restarts):
        al = rng.permutation(N); cur = chi(al, A, B); improved = True
        while improved:
            improved = False
            for i in rng.permutation(N):
                for j in rng.permutation(N):
                    if i >= j:
                        continue
                    al[i], al[j] = al[j], al[i]; v = chi(al, A, B)
                    if v > cur + 1e-9:
                        cur = v; improved = True
                    else:
                        al[i], al[j] = al[j], al[i]
        if cur > best:
            best = cur; bal = al.copy()
    return best, bal


if __name__ == "__main__":
    t0 = time.time(); rng = np.random.default_rng(29)
    A, B = K.pairs()
    real, al = climb(A, B, rng)
    print(f"real pages: climbed chi-square {real:.0f}   [{time.time() - t0:.0f}s]", flush=True)
    nulls = [climb(A, rng.permutation(B), rng)[0] for _ in range(12)]
    print(f"shuffled second runes, 12 texts: mean {np.mean(nulls):.0f}, sd {np.std(nulls):.0f}, range {min(nulls):.0f}-{max(nulls):.0f}   [{time.time() - t0:.0f}s]", flush=True)
    raw = open(os.path.join(K.ROOT, "data", "texts", "emerson_essays1.txt"), encoding="utf-8", errors="ignore").read()
    raw = raw[raw.find("*** START"):raw.find("*** END")].upper(); words = re.findall(r"[A-Z]+", raw)[30:]
    pl = []; tr = []
    for t in range(6):
        a = int(rng.integers(0, len(words) - 2896)); pi = rng.permutation(N); PA = []; PB = []; prev = -1
        for w in words[a:a + 2896]:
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
        PA = np.array(PA); PB = np.array(PB)
        pl.append(climb(PA, PB, rng)[0]); tr.append(chi(np.argsort(pi), PA, PB))
    print(f"planted, 6 texts: climbed {np.mean(pl):.0f} (range {min(pl):.0f}-{max(pl):.0f}); the true alphabet itself scores {np.mean(tr):.0f} (range {min(tr):.0f}-{max(tr):.0f})   [{time.time() - t0:.0f}s]")
