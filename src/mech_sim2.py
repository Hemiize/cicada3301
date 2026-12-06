"""Mechanism track, part 2: five alphabets per word (place mod 5) combined with different
disturbances; which one gives echo at 5, nothing at 4/6, ~86 doubles split like the real text.
Usage: python -u -I mech_sim2.py [trials]"""
import sys, os, random
sys.path.insert(0, os.path.dirname(__file__))
import mech_fp as F
import mech_sim as M

N = 29
rng = random.Random(1033)
M.rng = rng


def word5x(units, skip=0.0, leak=0.0, repl=0.0, nulls=0.0):
    """five fresh random alphabets per word, used cyclically; the cycle jumps one extra place with
    prob `skip` per rune; a would-be double is re-drawn (prob 1-leak); `repl` share of runes is
    enciphered outside (random rune, chain continues from the previous chained rune);
    `nulls` random runes inserted afterwards."""
    out = []
    for u in units:
        prev = None; nu = []
        for w in u:
            A = [rng.sample(range(N), N) for _ in range(5)]
            ph = 0; nw = []
            for p in w:
                if rng.random() < repl:
                    nw.append(rng.randrange(N))        # outside the chain: prev unchanged
                    continue
                c = A[ph % 5][p]
                if c == prev and rng.random() >= leak:
                    c = rng.choice([x for x in range(N) if x != prev])
                nw.append(c); prev = c
                ph += 1
                if rng.random() < skip:
                    ph += 1
            nu.append(nw)
        out.append(nu)
    return M.insert_nulls(out, nulls) if nulls else out


MECH = {
    "w5 plain (no rule)": lambda U: word5x(U, leak=1.0),
    "w5 + leak19": lambda U: word5x(U, leak=0.19),
    "w5 + nulls10": lambda U: word5x(U, nulls=0.10),
    "w5 + repl10": lambda U: word5x(U, repl=0.10),
    "w5 + skip13 + leak19": lambda U: word5x(U, skip=0.13, leak=0.19),
    "w5 + skip13 + repl10": lambda U: word5x(U, skip=0.13, repl=0.10),
    "w5 + skip25 + leak19": lambda U: word5x(U, skip=0.25, leak=0.19),
    "w5 + repl20": lambda U: word5x(U, repl=0.20, leak=0.0),
}

KEYS = ["ndbl", "dbl_in", "dbl_x", "lag2", "w2", "w3", "w4", "w5", "w6", "w7", "mean_wl", "wl2", "r1"]


def main():
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    sys.stdout.reconfigure(encoding="utf-8")
    real = F.fingerprint(F.real_units())
    print(f"{'REAL':24s}", F.fmt(real, KEYS))
    for spelling in ("runes", "letters"):
        words = F.emerson_words(spelling)
        print(f"\n=== plaintext spelling: {spelling}")
        for name, fn in MECH.items():
            fps = [F.fingerprint(fn(F.sample_units(words, rng=rng))) for _ in range(trials)]
            print(f"{name:24s}", F.fmt(F.summarize(fps), KEYS)); sys.stdout.flush()


if __name__ == "__main__":
    main()
