"""Hidden cipher alphabet, second test: the plaintext numbering is taken as the Gematria order, so the
differences of runes five apart inside a word must follow the ENGLISH difference table D (from Emerson,
rune spelling, places j and j+5 of one word) once the cipher runes are numbered by the hidden alphabet.
Climb the numbering to maximise sum log(29 (0.7 D[d] + 0.3 / 29)).  A fixed target table over-fits far less
than a free chi-square.  Compared with shuffled pairs and planted texts.  Both signs of the difference."""
import sys, os, re, time
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kw_alphabet_echo as K
from words2 import rune_spell
N = 29
raw = open(os.path.join(K.ROOT, "data", "texts", "emerson_essays1.txt"), encoding="utf-8", errors="ignore").read()
raw = raw[raw.find("*** START"):raw.find("*** END")].upper(); WORDS = re.findall(r"[A-Z]+", raw)[30:]


def english_table(words):
    h = np.full(N, 1.0)
    for w in words:
        try:
            p = rune_spell(w)
        except Exception:
            continue
        for j in range(len(p) - 5):
            h[(p[j] - p[j + 5]) % N] += 1
    return h / h.sum()


D = english_table(WORDS[:60000]); LD = np.log(N * (0.7 * D + 0.3 / N))


def score(al, A, B):
    return LD[(al[A] - al[B]) % N].sum()


def climb(A, B, rng, restarts=20):
    best = -1e9
    for r in range(restarts):
        al = rng.permutation(N); cur = score(al, A, B); improved = True
        while improved:
            improved = False
            for i in rng.permutation(N):
                for j in rng.permutation(N):
                    if i >= j:
                        continue
                    al[i], al[j] = al[j], al[i]; v = score(al, A, B)
                    if v > cur + 1e-9:
                        cur = v; improved = True
                    else:
                        al[i], al[j] = al[j], al[i]
        best = max(best, cur)
    return best


def plant(rng, dodge=True):
    a = int(rng.integers(60000, len(WORDS) - 2896)); pi = rng.permutation(N); PA = []; PB = []; prev = -1
    for w in WORDS[a:a + 2896]:
        try:
            p = rune_spell(w)
        except Exception:
            continue
        kk = rng.integers(0, N, 5); c = []; clock = 0
        for q in p:
            y = int(pi[(q + kk[clock % 5]) % N])
            if dodge and y == prev:
                clock += 1; y = int(pi[(q + kk[clock % 5]) % N])
            c.append(y); prev = y; clock += 1
        for jj in range(len(c) - 5):
            PA.append(c[jj]); PB.append(c[jj + 5])
    return np.array(PA), np.array(PB), np.argsort(pi)


if __name__ == "__main__":
    t0 = time.time(); rng = np.random.default_rng(31)
    print("English difference table (x 29):", " ".join(f"{v * N:.2f}" for v in D))
    A, B = K.pairs()
    print(f"real pages, Gematria order itself: {score(np.arange(N), A, B):+.1f}")
    real = climb(A, B, rng); print(f"real pages: climbed log-likelihood {real:+.1f}   [{time.time() - t0:.0f}s]", flush=True)
    nulls = [climb(A, rng.permutation(B), rng) for _ in range(20)]
    print(f"shuffled second runes, 20 texts: mean {np.mean(nulls):+.1f}, sd {np.std(nulls):.1f}, range {min(nulls):+.1f} to {max(nulls):+.1f}   [{time.time() - t0:.0f}s]", flush=True)
    pl = []; tr = []
    for t in range(8):
        PA, PB, al = plant(rng); pl.append(climb(PA, PB, rng)); tr.append(score(al, PA, PB))
    print(f"planted, 8 texts: climbed {np.mean(pl):+.1f} (range {min(pl):+.1f} to {max(pl):+.1f}); the true alphabet scores {np.mean(tr):+.1f} (range {min(tr):+.1f} to {max(tr):+.1f})   [{time.time() - t0:.0f}s]")
