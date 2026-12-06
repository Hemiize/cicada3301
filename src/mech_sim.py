"""Mechanism track: simulate candidate encipherment procedures on English (Emerson) with the
real word layout statistics and compare the full fingerprint with sections 7-15.
Usage: python -u -I mech_sim.py [trials]"""
import sys, os, random, math
sys.path.insert(0, os.path.dirname(__file__))
import mech_fp as F

N = 29
rng = random.Random(3301)


def flat(units):
    return [x for u in units for w in u for x in w]


def rebuild(units, stream):
    it = iter(stream); out = []
    for u in units:
        out.append([[next(it) for _ in w] for w in u])
    return out


# ---------- encipherment cores (work per unit on the rune stream) ----------

def vig(units, reject=False, leak=0.0):
    out = []
    for u in units:
        prev = None; nu = []
        for w in u:
            nw = []
            for p in w:
                c = (p + rng.randrange(N)) % N
                if reject and c == prev and rng.random() >= leak:
                    while c == prev:
                        c = (p + rng.randrange(N)) % N
                nw.append(c); prev = c
            nu.append(nw)
        out.append(nu)
    return out


def chain(units):
    """c_i = c_(i-1) + step, step uniform 1..28 (any keyed injective step table looks like this)."""
    out = []
    for u in units:
        prev = rng.randrange(N); nu = []
        for w in u:
            nw = []
            for p in w:
                c = (prev + 1 + rng.randrange(N - 1)) % N
                nw.append(c); prev = c
            nu.append(nw)
        out.append(nu)
    return out


def insert_nulls(units, q):
    """after encryption: a random rune before or after each rune with prob q/2 each (inside its word)."""
    out = []
    for u in units:
        nu = []
        for w in u:
            nw = []
            for x in w:
                if rng.random() < q / 2:
                    nw.append(rng.randrange(N))
                nw.append(x)
                if rng.random() < q / 2:
                    nw.append(rng.randrange(N))
            nu.append(nw)
        out.append(nu)
    return out


def replace_runes(units, q):
    return [[[rng.randrange(N) if rng.random() < q else x for x in w] for w in u] for u in units]


def hidden_spaces(units):
    """plaintext word break is one chain step that is not printed: chain runs over runes + breaks."""
    out = []
    for u in units:
        prev = rng.randrange(N); nu = []
        for w in u:
            prev = (prev + 1 + rng.randrange(N - 1)) % N      # the hidden step for the break
            nw = []
            for p in w:
                c = (prev + 1 + rng.randrange(N - 1)) % N
                nw.append(c); prev = c
            nu.append(nw)
        out.append(nu)
    return out


def chain_reset_class(units, cls):
    """no-repeat chain, but the rule is suspended when the plaintext rune is in cls."""
    out = []
    for u in units:
        prev = rng.randrange(N); nu = []
        for w in u:
            nw = []
            for p in w:
                if p in cls:
                    c = rng.randrange(N)
                else:
                    c = (prev + 1 + rng.randrange(N - 1)) % N
                nw.append(c); prev = c
            nu.append(nw)
        out.append(nu)
    return out


def phase5(units):
    """Vigenere + rejection; rejection consumes a key element; check skipped when key index % 5 == 0."""
    out = []
    for u in units:
        prev = None; k = rng.randrange(5); nu = []
        for w in u:
            nw = []
            for p in w:
                c = (p + rng.randrange(N)) % N
                while c == prev and k % 5 != 0:
                    k += 1; c = (p + rng.randrange(N)) % N
                k += 1
                nw.append(c); prev = c
            nu.append(nw)
        out.append(nu)
    return out


def word5(units, q_null=0.10):
    """per word five fresh random alphabets used at place j mod 5; rejection by redrawing a
    random rune != previous (fingerprint only); then nulls."""
    out = []
    for u in units:
        prev = None; nu = []
        for w in u:
            A = [rng.sample(range(N), N) for _ in range(5)]
            nw = []
            for j, p in enumerate(w):
                c = A[j % 5][p]
                if c == prev:
                    c = rng.choice([x for x in range(N) if x != prev])
                nw.append(c); prev = c
            nu.append(nw)
        out.append(nu)
    return insert_nulls(out, q_null) if q_null else out


def playfair_poly(units):
    """digraphic: each plaintext digraph -> cipher digraph with two different runes (fresh random
    pairing per digraph), digraphs run through the stream ignoring word breaks."""
    s = flat(units); out = []
    for i in range(0, len(s) - 1, 2):
        a = rng.randrange(N); b = rng.randrange(N - 1); b = b + (b >= a)
        out += [a, b]
    if len(s) % 2:
        out.append(rng.randrange(N))
    return rebuild(units, out)


def block_seams(units, mean=5.3):
    """no-double text cut into blocks of random length (geometric, mean ~5.3) and the blocks reversed
    in place: inside a block adjacency is kept, at seams it is new."""
    c = chain(units)
    s = flat(c); out = []; i = 0
    while i < len(s):
        L = 1
        while rng.random() > 1 / mean:
            L += 1
        out += s[i:i + L][::-1]; i += L
    return rebuild(units, out)


def merge_digraphs(units):
    """letter-spelled plaintext; then ~? nothing: helper not used"""
    return units


MECH = {
    "random_runes": lambda U: [[[rng.randrange(N) for _ in w] for w in u] for u in U],
    "vig_plain": lambda U: vig(U),
    "vig_reject": lambda U: vig(U, True),
    "vig_reject_leak19": lambda U: vig(U, True, 0.19),
    "chain": chain,
    "chain+nulls10": lambda U: insert_nulls(chain(U), 0.10),
    "vig_reject+nulls10": lambda U: insert_nulls(vig(U, True), 0.10),
    "chain+replace10": lambda U: replace_runes(chain(U), 0.096),
    "hidden_spaces": hidden_spaces,
    "chain_reset_E": lambda U: chain_reset_class(U, {18}),
    "chain_reset_ET": lambda U: chain_reset_class(U, {18, 16}),
    "phase5": phase5,
    "word5+nulls10": word5,
    "word5_nonull": lambda U: word5(U, 0),
    "playfair_poly": playfair_poly,
    "block_seams": block_seams,
}


def main():
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    sys.stdout.reconfigure(encoding="utf-8")
    real = F.fingerprint(F.real_units())
    print("REAL                 ", F.fmt(real))
    for spelling in ("runes", "letters"):
        words = F.emerson_words(spelling)
        print(f"\n=== plaintext spelling: {spelling}")
        for name, fn in MECH.items():
            fps = []
            for t in range(trials):
                U = F.sample_units(words, rng=rng)
                fps.append(F.fingerprint(fn(U)))
            s = F.summarize(fps)
            print(f"{name:21s}", F.fmt(s))
            sys.stdout.flush()


if __name__ == "__main__":
    main()
