"""agp: how much length noise would hide real English order?  Held-out Emerson chunks (letter spelling) whose
word lengths are disturbed before scoring with the agp_order models:
  nulls   each word gets Poisson(lam) extra runes
  jitter  each length moves by -1/0/+1 with probability q (not below 1)
  resample  a fraction q of the words gets a length drawn from the overall distribution (pure noise)
  pieces  the letter stream of the chunk cut at random places with the same number of pieces (a stream, not words)
Reports the MLE of f (bigram) and g (position) with their intervals; the unread text gives f <= 0.09, g <= 0.12."""
import sys, os
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import agp_corpus as A
import agp_order as O

rng = np.random.default_rng(7); OUT = []


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); OUT.append(s)


def main():
    E = A.english("emerson"); half = len(E) // 2
    mab = A.english("mabinogion"); bl = A.english("blake")
    M = O.Model([[t["ll"] for t in s] for s in mab + bl + E[half:]])
    chunks = [[[t["ll"] for t in s] for s in O.chunk(E[:half], 2896, st)] for st in (0, 400, 800, 1200)]
    allL = np.array([x for ch in chunks for s in ch for x in s])

    def run(name, fn):
        fs = []; gs = []; fl = []; gl = []
        for ch in chunks:
            ch2 = fn(ch)
            g, f = O.stats(M, ch2); fs.append(f[0]); gs.append(g[0]); fl.append(f[1]); gl.append(g[1])
        say(f"  {name:38s} f {np.mean(fs):.2f} (lower 95 % end {np.mean(fl):.2f}, smallest {min(fl):.2f})   g {np.mean(gs):.2f} (lower end {np.mean(gl):.2f}, smallest {min(gl):.2f})")
    say("planted English (4 held-out Emerson chunks of ~2,900 words), MLE of the surviving order:")
    run("clean", lambda ch: ch)
    for lam in (0.25, 0.5, 1.0, 2.0):
        run(f"nulls Poisson({lam})", lambda ch, lam=lam: [[int(x + rng.poisson(lam)) for x in s] for s in ch])
    for q in (0.25, 0.5, 1.0):
        run(f"jitter +-1 with prob {q}", lambda ch, q=q: [[max(1, int(x + (rng.choice([-1, 1]) if rng.random() < q else 0))) for x in s] for s in ch])
    for q in (0.25, 0.5, 0.75, 0.9):
        run(f"resample {q:.0%} of lengths", lambda ch, q=q: [[int(rng.choice(allL)) if rng.random() < q else x for x in s] for s in ch])

    def pieces(ch):
        stream = sum(sum(s) for s in ch); n = sum(len(s) for s in ch)
        cuts = np.sort(rng.choice(np.arange(1, stream), n - 1, replace=False)); lens = np.diff(np.r_[0, cuts, stream])
        out = []; p = 0
        for s in ch:
            out.append([int(v) for v in lens[p:p + len(s)]]); p += len(s)
        return out
    run("pieces (random cuts of the stream)", pieces)
    # piece length histogram vs English and the unread text
    U = A.unread(); L = U["L"]
    h_u = np.bincount(np.minimum(L, 12), minlength=13)[1:] / len(L)
    h_e = np.bincount(np.minimum(allL, 12), minlength=13)[1:] / len(allL)
    pc = pieces(chunks[0]); pl = np.array([x for s in pc for x in s]); h_p = np.bincount(np.minimum(pl, 12), minlength=13)[1:] / len(pl)
    say("\nlength shares 1..12+: unread " + " ".join(f"{x:.3f}" for x in h_u))
    say("                      English " + " ".join(f"{x:.3f}" for x in h_e))
    say("            random-cut pieces " + " ".join(f"{x:.3f}" for x in h_p))
    n = len(L); obs = np.bincount(np.minimum(L, 12), minlength=13)[1:]
    for nm, h in (("English letters", h_e), ("random cuts (geometric)", h_p)):
        e = np.maximum(h, 1e-4) * n; say(f"  chi-square of the unread lengths against {nm}: {((obs - e) ** 2 / e).sum():.0f} on 11 df")
    open(os.path.join(A.ROOT, "agp_noise.txt"), "w", encoding="utf-8").write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
