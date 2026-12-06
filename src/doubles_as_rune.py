"""Do the 86 surviving doubles mark one plaintext rune?
In a chain cipher c_i = c_(i-1) + step, with a step that is a product of key and plaintext,
the step is 0 (a double) exactly when the plaintext rune is the zero of the numbering.
Then the doubles sit where that rune sits in English words.  For every rune X: how often
it occurs in English (wanted: about 0.7 %), and how well the places of the doubles
(place of the second rune in its word, counted from the start and from the end, and the word
length) match the places of X in English words (log-likelihood gain over 'any rune', with the
gain of 2,000 random sets of 86 places for comparison).  English: Emerson and the solved pages."""
import sys, os, collections
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
from words2 import word_spans2, text_words, rune_spell, plain_spell
N = 29
rng = np.random.default_rng(1)
LAT = lp.LAT if hasattr(lp, "LAT") else None


def cls(j, L):
    return (min(j, 6), min(L - 1 - j, 6))            # place from the start and from the end


# doubles: place of the second rune
obs = []; allpl = []
for k in range(7, 16):
    c = np.array(lp.idx(S[k]))
    for a, b in word_spans2(S[k]):
        for i in range(a, b):
            allpl.append(cls(i - a, b - a))
            if i > 0 and c[i] == c[i - 1]:
                obs.append(cls(i - a, b - a))
print(len(obs), "doubles;", len(allpl), "runes")
keys = sorted(set(allpl)); kid = {x: n for n, x in enumerate(keys)}
ho = np.bincount([kid[x] for x in obs], minlength=len(keys)).astype(float)
ha = np.bincount([kid[x] for x in allpl], minlength=len(keys)).astype(float); pa = ha / ha.sum()


def corpus_tables(words):
    tot = np.zeros(len(keys)); per = np.zeros((N, len(keys))); cnt = np.zeros(N)
    for w in words:
        for j, x in enumerate(w):
            c = cls(j, len(w))
            if c in kid:
                tot[kid[c]] += 1; per[x, kid[c]] += 1
            cnt[x] += 1
    return tot, per, cnt


EM = [rune_spell(w) for w in text_words(os.path.join(os.path.dirname(__file__), "..", "data", "texts", "emerson_essays1.txt"))]
EL = [plain_spell(w) for w in text_words(os.path.join(os.path.dirname(__file__), "..", "data", "texts", "emerson_essays1.txt"))]
for label, words in (("Emerson, rune spelling", EM), ("Emerson, letter spelling", EL)):
    tot, per, cnt = corpus_tables(words)
    rows = []
    sims_idx = [rng.choice(len(allpl), 86, replace=False) for _ in range(2000)]
    apid = np.array([kid[x] for x in allpl])
    for X in range(N):
        if cnt[X] < 50:
            continue
        ratio = ((per[X] + 0.5) / (per[X] + 0.5).sum()) / ((tot + 0.5) / (tot + 0.5).sum())    # how much more often X sits at this place than any rune
        lr = np.log(ratio)
        gain = float((ho * lr).sum())
        sims = np.array([lr[apid[s]].sum() for s in sims_idx])
        rows.append((gain, (gain - sims.mean()) / sims.std(), float(np.mean(sims >= gain)), X, 100 * cnt[X] / cnt.sum()))
    rows.sort(reverse=True)
    print(label + ": rune, share in English, gain of the doubles' places (z against random places, P)")
    for gain, z, p, X, f in rows[:8]:
        print(f"   {lp.to_latin([X]):3s} {f:5.2f} %   gain {gain:+6.1f}  z {z:+.1f}  P {p:.3f}")
    print("   runes with a share of 0.3-1.5 %: " + ", ".join(f"{lp.to_latin([X])} {f:.2f} % (z {z:+.1f})" for gain, z, p, X, f in sorted(rows, key=lambda r: r[4]) if 0.3 <= f <= 1.5))
print("places of the doubles (from start, from end; 6 = 6 or more): " + ", ".join(f"{keys[i]}: {int(ho[i])} (exp {86 * pa[i]:.1f})" for i in np.argsort(-ho)[:14]))
chi = float((((ho - 86 * pa) ** 2 / (86 * pa))[86 * pa > 1.5]).sum()); print(f"chi-square of the doubles' places against all runes (cells with expectation > 1.5): {chi:.1f} on {int((86 * pa > 1.5).sum()) - 1} df")

# power: what z would the test give if the doubles really marked rune X (86 places drawn from X's places in English)?
tot, per, cnt = corpus_tables(EM)
apid = np.array([kid[x] for x in allpl])
for X in (lp.RUNE_IDX_LAT["EA"] if hasattr(lp, "RUNE_IDX_LAT") else 28, 21, 0, 6):
    ratio = ((per[X] + 0.5) / (per[X] + 0.5).sum()) / ((tot + 0.5) / (tot + 0.5).sum()); lr = np.log(ratio)
    sims = np.array([lr[apid[rng.choice(len(allpl), 86, replace=False)]].sum() for _ in range(2000)])
    px = per[X] / per[X].sum()
    zs = [(lr[rng.choice(len(keys), 86, p=px)].sum() - sims.mean()) / sims.std() for _ in range(300)]
    print(f"power, rune {lp.to_latin([X])}: z if the doubles marked it: mean {np.mean(zs):+.1f}, 5 % quantile {np.quantile(zs, .05):+.1f}")
