"""Periodic key in WORD-INDEXED position, one section at a time (round 12 tested it pooled).
Position laws inside the section: A = 5*word + place mod 5, B, C (see section_sweep.py),
W = word number with the place class kept apart (period counted in words).
For every period P the table (position mod P) x rune is tested (any tableau).  The score is
standardised against the same table with the runes of the section shuffled."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import section_sweep as SS
N = 29
rng = np.random.default_rng(8)

def chi(pos, c, P):
    t = np.bincount((pos % P) * N + c, minlength=P * N).reshape(P, N).astype(float)
    r = t.sum(1, keepdims=True); e = r * np.bincount(c, minlength=N)[None, :] / len(c)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(e > 0, (t - e) ** 2 / e, 0).sum()

def scan(c, pos, periods, nsh=30):
    real = np.array([chi(pos, c, P) for P in periods])
    sh = np.array([[chi(pos, rng.permutation(c), P) for P in periods] for _ in range(nsh)])
    return (real - sh.mean(0)) / sh.std(0)

def run(DATA, label, maxP=600):
    rows = []
    for k in SS.SECS:
        c, idx, place = DATA[k]
        for law in "ABC":
            per = np.arange(2, maxP + 1); z = scan(c, idx[law], per)
            o = np.argsort(-z)[:2]
            rows += [(float(z[i]), k, law, int(per[i])) for i in o]
        per = np.arange(1, maxP // 5 + 1)
        z = scan(c, idx["D"] * 5 + place, per * 5)     # word period, place class apart
        o = np.argsort(-z)[:2]
        rows += [(float(z[i]), k, "W", int(per[i])) for i in o]
    rows.sort(reverse=True)
    print(label)
    for z, k, law, P in rows[:8]:
        print(f"   z {z:6.2f}  section {k:2d}  law {law}  period {P}{' words' if law == 'W' else ''}")
    sys.stdout.flush()

if __name__ == "__main__":
    # control: section 12, English, 10 % nulls, word key of period 28 words (5 alphabets per word, 29 random alphabets)
    from fingerprint import prose_corpus
    c, idx, place = SS.DATA[12]; nr = len(c); saved = c.copy()
    eng = np.array(prose_corpus("runes", "train")[:nr]); nulls = rng.random(nr) < 0.10
    TAB = np.array([rng.permutation(N) for _ in range(N)]); key = rng.integers(0, N, (56, 5))
    for Pw in (28, 56):
        c[:] = np.where(nulls, rng.integers(0, N, nr), TAB[key[idx["D"] % Pw, place], eng])
        run(SS.DATA, f"control: section 12 with a key of period {Pw} words")
    c[:] = saved
    run(SS.DATA, "real text")
