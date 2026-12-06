"""Mechanism track, follow-up 2: joint comparison of the surviving mechanism families over a fixed
set of fingerprint statistics, on two plaintext sources (Emerson, solved LP plaintext) in rune and
letter spelling.  Models (rates fixed in advance, not fitted per statistic):
  A   five fresh alphabets per word + cycle slip 13 % + 19 % leak at random places
  A0  no echo: Vigenere with rejection + 19 % leak
  B   five alphabets per word + fillers (each word: a filler before each rune and after the last rune,
      prob q = 0.09 each, so fillers stand at both word edges and inside)
  B0  no echo: chain + the same fillers
  CT  letter spelling, plaintext T enciphered outside the chain (random rune, chain continues from
      the previous chained rune) + five alphabets per word
  CT0 same, no echo (Vigenere with strict rejection + T outside)
  CE / CE0  the same with plaintext E in rune spelling
Statistics (15, fixed before the run): ndbl, xshare (share of doubles across word breaks), lag2,
in-word equal rate at lag 2..9, mean word length, share of 1-, 2-, 3-rune words.
Usage: python -u -I mech_joint.py [trials]"""
import sys, os, re, math, random
sys.path.insert(0, os.path.dirname(__file__))
import lp, words2
import mech_fp as F
import mech_sim as M

N = 29
rng = random.Random(3301)
M.rng = rng
ROOT = os.path.join(os.path.dirname(__file__), "..")
T_LET = lp.LAT.index("T")
E_RUNE = lp.LAT.index("E")


def lp_words(spelling):
    raw = open(os.path.join(ROOT, "solved_plaintext.txt"), encoding="utf-8").read()
    raw = "\n".join(l for l in raw.splitlines() if not l.startswith("==="))
    out = []
    for tok in re.findall(r"[A-Z]+", raw):
        try:
            w = words2.plain_spell(tok) if spelling == "letters" else lp.word_key(tok)
        except (ValueError, KeyError):
            continue
        if w:
            out.append(w)
    return out


def sample(words, n_runes=12956, unit_len=1600):
    i = rng.randrange(len(words)); units, cur, cl, got = [], [], 0, 0
    while got < n_runes:
        w = words[i % len(words)]; i += 1
        cur.append(list(w)); cl += len(w); got += len(w)
        if cl >= unit_len:
            units.append(cur); cur, cl = [], 0
    if cur:
        units.append(cur)
    return units


def encipher(units, echo=True, skip=0.0, leak=0.0, strict=True, trigger=None, fill=0.0):
    out = []
    for u in units:
        prev = None; nu = []
        for w in u:
            A = [rng.sample(range(N), N) for _ in range(5)] if echo else None
            ph = 0; nw = []
            for p in w:
                if fill and rng.random() < fill:
                    nw.append(rng.randrange(N))           # filler before the rune (outside the chain)
                if trigger is not None and p == trigger:
                    nw.append(rng.randrange(N)); ph += 1   # outside the chain, takes its alphabet place
                    continue
                c = A[ph % 5][p] if echo else (p + rng.randrange(N)) % N
                if c == prev and (strict and rng.random() >= leak):
                    c = rng.choice([x for x in range(N) if x != prev])
                nw.append(c); prev = c; ph += 1
                if skip and rng.random() < skip:
                    ph += 1
            if fill and rng.random() < fill:
                nw.append(rng.randrange(N))               # filler after the last rune
            nu.append(nw)
        out.append(nu)
    return out


STATS = ["ndbl", "xshare", "lag2", "w2", "w3", "w4", "w5", "w6", "w7", "w8", "w9", "mean_wl", "wl1", "wl2", "wl3"]


def fp(units):
    f = F.fingerprint(units)
    nwords = sum(len(u) for u in units); nx = nwords - len(units)
    xcount = f["dbl_x"] * nx
    f["xshare"] = xcount / max(1, f["ndbl"])
    for k in (8, 9):
        pass
    return f


def fingerprint_full(units):
    f = fp(units)
    # w8, w9 are in fingerprint as w8/w9
    return f


MODELS = {
    "A   w5+slip13+leak19": dict(echo=True, skip=0.13, leak=0.19),
    "A0  noecho+leak19": dict(echo=False, leak=0.19),
    "B   w5+fill.09": dict(echo=True, fill=0.09),
    "B0  noecho+fill.09": dict(echo=False, fill=0.09),
}
TRIG = {
    "letters": {"CT  w5+T outside": dict(echo=True, trigger=T_LET), "CT0 noecho+T outside": dict(echo=False, trigger=T_LET)},
    "runes": {"CE  w5+E outside": dict(echo=True, trigger=E_RUNE), "CE0 noecho+E outside": dict(echo=False, trigger=E_RUNE)},
}


def main():
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 25
    sys.stdout.reconfigure(encoding="utf-8")
    real = fp(F.real_units())
    print("REAL " + " ".join(f"{k}={real[k]:.4g}" for k in STATS) + f"  (r1={real['r1']:.3f})")
    results = []
    for src in ("Emerson", "LP"):
        for spelling in ("runes", "letters"):
            words = F.emerson_words(spelling) if src == "Emerson" else lp_words(spelling)
            models = dict(MODELS); models.update(TRIG[spelling])
            print(f"\n=== source {src}, {spelling} spelling ({len(words)} words)")
            for name, kw in models.items():
                fs = [fp(encipher(sample(words), **kw)) for _ in range(trials)]
                zs, ll = {}, 0.0
                parts = []
                for k in STATS:
                    xs = [f[k] for f in fs]
                    m = sum(xs) / len(xs); sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) or 1e-9
                    z = (real[k] - m) / sd; zs[k] = z
                    ll += -0.5 * z * z - math.log(sd)
                    parts.append(f"{k}={m:.4g}({z:+.1f})")
                chi = sum(z * z for z in zs.values())
                cipher_chi = sum(zs[k] ** 2 for k in STATS[:11])
                results.append((src, spelling, name, chi, cipher_chi, ll))
                print(f"{name:22s} sumz2={chi:6.1f} cipher-only={cipher_chi:6.1f} logL={ll:8.1f} | " + " ".join(parts))
                sys.stdout.flush()
    print("\nranking by cipher-only sum z^2 (ndbl, xshare, lag2, w2..w9; 11 stats):")
    for r in sorted(results, key=lambda r: r[4]):
        print(f"  {r[0]:8s} {r[1]:8s} {r[2]:22s} cipher-only={r[4]:6.1f}  all15={r[3]:6.1f}")


if __name__ == "__main__":
    main()
