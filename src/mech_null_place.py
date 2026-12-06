"""Mechanism track: can inserted null runes explain where the 86 doubles sit, if nulls prefer
word boundaries?  Interior-gap nulls (rate a) and boundary nulls (rate b, joining the word before
or after with prob 1/2) are mixed; dLL against 'leak at random places' for every ratio b/a."""
import sys, os, math
sys.path.insert(0, os.path.dirname(__file__))
import mech_fp as F
import mech_letter_trigger as T

CATS = T.CATS


def parts(words):
    ci = dict.fromkeys(CATS, 0.0); cb = dict.fromkeys(CATS, 0.0)
    for wi, w in enumerate(words):
        L = len(w)
        for g in range(1, L):
            ci[T.cat_of_pair(L + 1, g - 1)] += 1; ci[T.cat_of_pair(L + 1, g)] += 1
        if wi:
            pl = len(words[wi - 1]) + 1
            cb[T.cat_of_pair(pl, pl - 2)] += 0.5; cb["x"] += 0.5
            cb["x"] += 0.5; cb[T.cat_of_pair(L + 1, 0)] += 0.5
    return ci, cb


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    obs, base_real = T.real_doubles()
    n = sum(obs.values()); tot = sum(base_real.values())
    base_share = {k: base_real[k] / tot for k in CATS}
    ll0 = T.loglik(obs, base_share)
    print("observed", obs)
    for spelling in ("runes", "letters"):
        words = F.emerson_words(spelling)
        be = T.adj_counts(words); bt = sum(be.values())
        ci, cb = parts(words)
        print(f"--- {spelling}")
        for ratio in (0, 0.5, 1, 2, 3, 5, 10, 1e9):
            c = {k: ci[k] + ratio * cb[k] * (1 if ratio < 1e8 else 1) for k in CATS} if ratio < 1e8 else cb
            s = sum(c.values())
            r = {k: (c[k] / s) / (be[k] / bt) * base_share[k] for k in CATS}
            z = sum(r.values()); sh = {k: r[k] / z for k in CATS}
            print(f"b/a={ratio:<6g} expected " + " ".join(f"{k}={n*sh[k]:.1f}" for k in CATS)
                  + f"  dLL={T.loglik(obs, sh)-ll0:+.2f}")


if __name__ == "__main__":
    main()
