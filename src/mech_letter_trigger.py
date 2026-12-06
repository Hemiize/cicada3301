"""Mechanism track: (1) where do the surviving doubles sit (across a word break / first pair /
middle / last pair of a word) compared with what different leak mechanisms predict:
 - leak at random places (check suspended, replaced runes): proportional to all adjacencies
 - null runes inserted into the stream (each null makes two random pairs)
 - one plaintext rune X enciphered outside the chain (both pairs next to X random)
(2) multinomial log-likelihood for each model."""
import sys, os, math, random
sys.path.insert(0, os.path.dirname(__file__))
import mech_fp as F
import lp

CATS = ["x", "f", "m", "l"]


def cat_of_pair(L, j):
    """pair (j, j+1) inside a word of length L"""
    if j == 0:
        return "f"
    if j == L - 2:
        return "l"
    return "m"


def adj_counts(words_seq):
    c = dict.fromkeys(CATS, 0)
    for wi, w in enumerate(words_seq):
        L = len(w)
        if wi:
            c["x"] += 1
        for j in range(L - 1):
            c[cat_of_pair(L, j)] += 1
    return c


def real_doubles():
    c = dict.fromkeys(CATS, 0)
    base = dict.fromkeys(CATS, 0)
    for u in F.real_units():
        b = adj_counts(u)
        for k in CATS:
            base[k] += b[k]
        prev = None
        for w in u:
            L = len(w)
            if prev is not None and prev[-1] == w[0]:
                c["x"] += 1
            for j in range(L - 1):
                if w[j] == w[j + 1]:
                    c[cat_of_pair(L, j)] += 1
            prev = w
    return c, base


def trigger_cats(words, pred):
    """random pairs next to every plaintext rune for which pred(rune) is true."""
    c = dict.fromkeys(CATS, 0.0)
    for wi, w in enumerate(words):
        L = len(w)
        for j, x in enumerate(w):
            if not pred(x):
                continue
            # left pair
            if j == 0:
                if wi:
                    c["x"] += 1
            else:
                c[cat_of_pair(L, j - 1)] += 1
            # right pair
            if j == L - 1:
                if wi + 1 < len(words):
                    c["x"] += 1
            else:
                c[cat_of_pair(L, j)] += 1
    return c


def null_cats(words):
    """null inserted with equal probability into every gap (interior and word-boundary gaps;
    a boundary null joins the word before or after with prob 1/2): count random pairs."""
    c = dict.fromkeys(CATS, 0.0)
    for wi, w in enumerate(words):
        L = len(w)
        # interior gaps: null inside -> word length L+1, two random pairs at (g-1,g) and (g,g+1)
        for g in range(1, L):
            L2 = L + 1
            c[cat_of_pair(L2, g - 1)] += 1
            c[cat_of_pair(L2, g)] += 1
        if wi:
            # boundary gap before w: half the time the null ends the previous word, half starts w
            pl = len(words[wi - 1]) + 1
            c[cat_of_pair(pl, pl - 2)] += 0.5; c["x"] += 0.5
            c["x"] += 0.5; c[cat_of_pair(L + 1, 0)] += 0.5
    return c


def loglik(obs, expshare):
    n = sum(obs.values())
    return sum(obs[k] * math.log(max(1e-12, expshare[k])) for k in CATS)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    obs, base_real = real_doubles()
    n = sum(obs.values())
    print("observed doubles by category:", obs, " all adjacencies (real):", base_real)
    tot = sum(base_real.values())
    base_share = {k: base_real[k] / tot for k in CATS}
    ll0 = loglik(obs, base_share)
    print(f"model 'leak at random places' expected: " + " ".join(f"{k}={n*base_share[k]:.1f}" for k in CATS), f"LL={ll0:.2f}")
    for spelling in ("runes", "letters"):
        words = F.emerson_words(spelling)
        be = adj_counts(words)
        bt = sum(be.values())
        # transfer: share_model_real = share_model_emerson * (base_real/base_emerson), renormalised
        def transfer(c):
            s = sum(c.values())
            r = {k: (c[k] / s) / (be[k] / bt) * base_share[k] for k in CATS}
            z = sum(r.values())
            return {k: r[k] / z for k in CATS}
        print(f"\n--- plaintext spelling {spelling}")
        sh = transfer(null_cats(words))
        print(f"nulls inserted in gaps      expected: " + " ".join(f"{k}={n*sh[k]:.1f}" for k in CATS), f"dLL={loglik(obs, sh)-ll0:+.2f}")
        freq = [0] * 29
        for w in words:
            for x in w:
                freq[x] += 1
        T = sum(freq)
        rows = []
        for X in range(29):
            if freq[X] / T < 0.01:
                continue
            sh = transfer(trigger_cats(words, lambda x, X=X: x == X))
            rows.append((loglik(obs, sh) - ll0, lp.LAT[X], freq[X] / T, sh))
        vow = {lp.LAT.index(v) for v in ("A", "E", "I", "O", "U", "Y")}
        sh = transfer(trigger_cats(words, lambda x: x in vow))
        rows.append((loglik(obs, sh) - ll0, "vowels", sum(freq[v] for v in vow) / T, sh))
        for d, name, f, sh in sorted(rows, reverse=True):
            print(f"trigger {name:6s} freq {f:.3f} (doubles predicted {2*f*T/T*12947/28.5:.0f}) expected: "
                  + " ".join(f"{k}={n*sh[k]:.1f}" for k in CATS) + f"  dLL={d:+.2f}")
    # null distribution of dLL for the random-leak model itself (how much does chance move it?)
    rng = random.Random(1)
    ds = []
    for _ in range(2000):
        o = dict.fromkeys(CATS, 0)
        for _ in range(n):
            r = rng.random(); a = 0
            for k in CATS:
                a += base_share[k]
                if r < a:
                    o[k] += 1; break
        ds.append(o)
    print("\n(for scale: under the random-leak model the observed counts would scatter with sd per cell "
          + " ".join(f"{k}={math.sqrt(n*base_share[k]*(1-base_share[k])):.1f}" for k in CATS) + ")")


if __name__ == "__main__":
    main()
