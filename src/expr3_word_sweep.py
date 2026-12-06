"""Larger enumeration of integer sequences under the word-indexed, tableau-free tests.
The three-level compositions f(g(h(b(n)))), the triples a +- b +- c of 20 core sequences, the
shifted pairs h1(n) op h2(n+1) and the pairwise sums, differences and products of the one-level
sequences were so far only run as additive keys on the first 60 runes of each section
(expr_decode2.py).  Here they are tested without assuming any alphabet, on sections 7-15 as one
text, with the index laws
   R  rune number      A  5 * word + place mod 5      E  word + place mod 5
   D  one value per word (place classes kept apart)
key offsets 0-300.  Statistic: chi-square of the table 'key value mod 29 x rune', standardised per
law over all sequences and offsets.  A true key gives about 200 (control).
Usage: expr3_word_sweep.py control | part parts | sec part parts | steps part parts   (steps: the non-zero cipher steps instead of the runes; sec: each section alone, key index restarting)"""
import sys, os, time, itertools
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["EXPR_NOFF"] = "2300"; os.environ.setdefault("EXPR_LIM", "3200000")
_argv = sys.argv; sys.argv = ["x"]
import expr_sweep as e
sys.argv = _argv
import lp
from solved import S
from words2 import word_spans2
import section_sweep as SS
N = 29; NOFF = 301
KM = int(os.environ.get("EXPR3_MOD", "29"))      # modulus of the key classes (28: a cipher like c = p * g^k only depends on k mod 28)
CORE = ["n", "p_n", "phi(n)", "phi(p_n)", "sigma(n)", "tau(n)", "pi(n)", "composite_n", "prime(p_n)", "semiprime_n", "x^2(n)", "x(x+1)/2(n)",
        "digsum(n)", "nextprime(n)", "prevprime(p_n)", "gpf(n)", "rad(n)", "sopfr(n)", "squarefree_n", "phi(composite_n)"]


def build():
    cs = []; idx = {x: [] for x in "RAED"}; place = []; pos = 0; w0 = 0
    for k in range(7, 16):
        c = np.array(lp.idx(S[k])); cs.append(c)
        for a, b in word_spans2(S[k]):
            j = np.arange(b - a) % 5
            idx["R"].append(pos + np.arange(a, b)); idx["A"].append(5 * w0 + j); idx["E"].append(w0 + j); idx["D"].append(np.full(b - a, w0)); place.append(j)
            w0 += 1
        pos += len(c)
    return np.concatenate(cs), {x: np.concatenate(v) for x, v in idx.items()}, np.concatenate(place)


C, IDX, PLACE = build()


def build_sections():
    out = {}
    for k in SS.SECS:
        c = np.array(lp.idx(S[k])); idx = {x: [] for x in "RAED"}; place = []
        for w, (a, b) in enumerate(word_spans2(S[k])):
            j = np.arange(b - a) % 5
            idx["R"].append(np.arange(a, b)); idx["A"].append(5 * w + j); idx["E"].append(w + j); idx["D"].append(np.full(b - a, w)); place.append(j)
        out[k] = (c, {x: np.concatenate(v) for x, v in idx.items()}, np.concatenate(place))
    return out
NEED = int(IDX["A"].max()) + NOFF + 3


def tab(s, c, n, noff, place=None, B=100):
    nr = len(c); col = np.bincount(c, minlength=N).astype(float); R = N if place is None else 5 * N
    out = np.empty(noff)
    for a in range(0, noff, B):
        o = np.arange(a, min(a + B, noff)); nb = len(o)
        key = s[o[:, None] + n[None, :]]
        if place is not None:
            key = key + N * place[None, :]
        t = np.bincount(((np.arange(nb) * (R * N))[:, None] + key * N + c[None, :]).ravel(), minlength=nb * R * N).reshape(nb, R, N).astype(float)
        row = t.sum(2, keepdims=True); ex = row * col[None, None, :] / nr
        with np.errstate(divide="ignore", invalid="ignore"):
            x = np.where(ex > 0, (t - ex) ** 2 / ex, 0).sum((1, 2))
        df = ((row[:, :, 0] > 0).sum(1) - 1) * (N - 1)
        out[a:a + nb] = (x - df) / np.sqrt(2 * np.maximum(df, 1))
    return out


def streams(part, parts):
    l1 = e.gen_level1(); l2 = e.gen_level2(l1)
    j = 0
    def take():
        nonlocal j
        j += 1
        return (j - 1) % parts == part
    names1 = list(l1)
    if KM != N:      # the one- and two-level sequences themselves were never run with this modulus under the word laws
        for nm, v in list(l1.items()) + list(l2.items()):
            if take():
                yield nm, v[:NEED] % KM
    for a, b in itertools.combinations(names1, 2):
        if take():
            x, y = l1[a][:NEED] % KM, l1[b][:NEED] % KM
            yield f"{a} + {b}", x + y; yield f"{a} - {b}", x - y; yield f"{a} * {b}", x * y
    for nm, v in l2.items():
        for f in e.U:
            if take():
                w, ok = e.apply(f, v[:NEED])
                if ok.all():
                    yield f"{f}({nm})", w % KM
    core = [c for c in CORE if c in l1]
    for a, b, c3 in itertools.combinations(core, 3):
        if take():
            x, y, z = l1[a][:NEED] % KM, l1[b][:NEED] % KM, l1[c3][:NEED] % KM
            for s1, s2 in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                yield f"{a} {'+' if s1 > 0 else '-'} {b} {'+' if s2 > 0 else '-'} {c3}", x + s1 * y + s2 * z
    for a in names1:
        for b in names1:
            if take():
                x, y = l1[a][:NEED] % KM, l1[b][1:NEED + 1] % KM
                if len(y) < NEED:
                    continue
                yield f"{a} + {b}[n+1]", x + y; yield f"{a} - {b}[n+1]", x - y; yield f"{a} * {b}[n+1]", x * y


if __name__ == "__main__":
    t0 = time.time(); rng = np.random.default_rng(31)
    if sys.argv[1] == "control":
        from fingerprint import prose_corpus
        l1 = e.gen_level1()
        s0 = ((l1["phi(p_n)"][:NEED] * l1["sigma(n)"][1:NEED + 1]) % N).astype(np.int64)
        eng = np.array(prose_corpus("runes", "train")[:len(C)]); nulls = rng.random(len(C)) < 0.10
        for law in "RAED":
            if law == "D":
                T = np.array([[rng.permutation(N) for _ in range(N)] for _ in range(5)]); enc = T[PLACE, s0[123 + IDX[law]], eng]
            else:
                T = np.array([rng.permutation(N) for _ in range(N)]); enc = T[s0[123 + IDX[law]], eng]
            ctl = np.where(nulls, rng.integers(0, N, len(C)), enc)
            for tl in "RAED":
                z = tab(s0, ctl, IDX[tl], NOFF, PLACE if tl == "D" else None)
                print(f"control: key phi(p_n) * sigma(n+1) at offset 123 under law {law}, any tableau, 10 % fillers; tested with law {tl}: raw {z.max():.1f} at offset {int(z.argmax())}, other offsets at most {np.sort(z)[-2]:.1f}")
        print(f"[{time.time() - t0:.0f}s]"); sys.exit()
    stepmode = sys.argv[1] == "steps"
    if stepmode:      # chain view: the non-zero step c_i - c_(i-1) is the enciphered symbol (first rune of the text and the 86 doubles left out)
        sys.argv.pop(1); d = np.full(len(C), 0); d[1:] = (C[1:] - C[:-1]) % N; ok = d > 0
        C = d[ok]; IDX = {x: v[ok] for x, v in IDX.items()}; PLACE = PLACE[ok]
    persec = sys.argv[1] == "sec"
    if persec:
        sys.argv.pop(1); SEC = build_sections()
    part, parts = int(sys.argv[1]), int(sys.argv[2])
    acc = SS.Acc(); count = 0; skipped = 0; last = time.time()
    for name, raw in streams(part, parts):
        s = np.asarray(raw % KM).astype(np.int64)
        h = np.bincount(s, minlength=N)
        if len(s) < NEED or h.max() > 0.2 * len(s) or (h > 0).sum() < 12:
            skipped += 1; continue
        if persec:
            for k, (ck, ik, pk) in SEC.items():
                for law in "RAED":
                    acc.add((k, law, "tab"), tab(s, ck, ik[law], NOFF, pk if law == "D" else None), name)
        else:
            for law in "RAED":
                acc.add((0, law, "tab"), tab(s, C, IDX[law], NOFF, PLACE if law == "D" else None), name)
        count += 1
        if time.time() - last > 600:
            last = time.time(); print(f"  {count} sequences tested, {skipped} skipped  [{time.time() - t0:.0f}s]"); sys.stdout.flush()
    acc.report(f"three-level, triple and pair sequences part {part}/{parts}: {count} sequences ({skipped} skipped as too uneven or too short), laws R, A, E, D on {'each section alone (key restarts)' if persec else 'sections 7-15 as one text'}{', non-zero steps instead of runes' if stepmode else ''}{f', key classes mod {KM}' if KM != N else ''}, offsets 0-{NOFF - 1}")
    print(f"[{time.time() - t0:.0f}s]")
