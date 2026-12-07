"""agx: what could an attack built on the best-fitting mechanism (per place a rotor of 3 alphabets that
moves on by a non-zero step every word, slots renewed with prob 0.1, plus the same-length dodge)
get out of the text?  On planted texts (English enciphered by exactly that model, truth recorded):
  (1) oracle: the true alphabet classes among the runes of even-sum words (place, alphabet id);
      sizes, and how many cipher-equal pairs inside a class (each is one bit 'same plaintext letter');
  (2) blind classes the structure says to use: even-sum words, place j, windows of W text words;
      index of coincidence (x29) inside the classes, planted against the real text, both against
      the permutation null (words dealt out among slots of the same parity and length);
  (3) the decisive number: the share of same-class rune pairs in a blind class that truly share an
      alphabet (purity), which bounds any substitution solver run on such classes."""
import sys, os
sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, agx_lib as A, agx_models as G, agx_models2 as G2

rng = np.random.default_rng(31)


class RingT(G2.Ring):
    """Ring that also returns an id per alphabet (for the oracle)"""
    def __init__(s, rng, R=3, r=0.1):
        super().__init__(rng, R, r); s.ids = [[(j, t, 0) for t in range(R)] for j in range(5)]; s.gen = 0
    def mv(s):
        for j in range(5):
            s.i[j] = (s.i[j] + int(s.r.integers(1, s.R))) % s.R
            for t in range(s.R):
                if s.r.random() < s.rr:
                    s.K[j][t] = G.new_alph(s.r); s.gen += 1; s.ids[j][t] = (j, t, s.gen)
    def get(s, L, nt, na):
        s.mv(); s.cur = [s.ids[j][s.i[j]] for j in range(5)]
        return [s.K[j][s.i[j]] for j in range(5)]


def planted():
    """ring R=3 r=.1 + dodge .4 (class), as in agx_models2, recording alphabet ids and plaintext"""
    ks = RingT(rng); out = []; ids = []; pts = []; prev = -1; last = {}
    for nt, p in enumerate(G.plain(rng, "shuf")):
        L = len(p); Ak = ks.get(L, nt, nt); cur = list(ks.cur)
        y = np.array([Ak[j % 5][p[j]] for j in range(L)])
        def finish(y, cls):
            key = (cls, L)
            if key in last and nt - last[key][0] <= 12:
                ref = last[key][1]
                for j in range(L):
                    if y[j] == ref[j] and rng.random() < 0.4: y[j] = (y[j] + rng.integers(1, 29)) % 29
            return A.dbl_rule(y, prev, rng)
        y0 = finish(y, 0); y = y0
        if y.sum() % 2:
            while True:
                y = finish(rng.integers(0, 29, L), 1)
                if y.sum() % 2: break
            cur = None
        out.append(y); ids.append(cur); pts.append(p); prev = y[-1]; last[(int(y.sum() % 2), L)] = (nt, y)
    return out, ids, pts


def blind_ioc(words, W=5, perms=100):
    """even-sum words; class = (place j < 5, window floor(text word / W)); pairs inside classes"""
    Lw = np.array([len(x) for x in words]); beta = np.array([int(x.sum()) % 2 for x in words])
    ev = np.flatnonzero(beta == 0)
    def stat(order):
        eq = tot = 0
        for j in range(5):
            cls = {}
            for slot, wi in zip(ev, order):
                x = words[wi]
                if len(x) > j: cls.setdefault(slot // W, []).append(x[j])
            for v in cls.values():
                v = np.array(v); n = len(v)
                if n > 1:
                    h = np.bincount(v, minlength=29); eq += (h * (h - 1)).sum() / 2; tot += n * (n - 1) / 2
        return eq, tot
    e0, t0 = stat(ev)
    grp = [np.flatnonzero(Lw[ev] == l) for l in np.unique(Lw[ev])]
    nul = []
    for _ in range(perms):
        o = ev.copy()
        for g in grp: o[g] = ev[g][rng.permutation(len(g))]
        nul.append(stat(o)[0])
    return e0, t0, float(np.mean(nul)), float(np.std(nul))


print("blind classes (even-sum words, place j, windows of W text words): equal pairs / pairs, IoCx29, null")
RW = A.real_words()
for W in (4, 6):
    e0, t0, mu, sd = blind_ioc(RW, W)
    print(f"  REAL     W={W}: {int(e0)}/{int(t0)}  IoCx29 {29 * e0 / t0:.3f}   null {mu:.1f} +- {sd:.1f}   z {(e0 - mu) / sd:+.2f}")
stats = []
for s in range(10):
    words, ids, pts = planted()
    beta = np.array([int(x.sum()) % 2 for x in words])
    # oracle classes
    cl = {}
    for wi, (x, idl) in enumerate(zip(words, ids)):
        if beta[wi] or idl is None: continue
        for j in range(min(len(x), 5)):
            cl.setdefault(idl[j], []).append((wi, j, x[j], pts[wi][j]))
    sizes = np.array([len(v) for v in cl.values()])
    eqc = sum(int((np.bincount([u[2] for u in v], minlength=29) * (np.bincount([u[2] for u in v], minlength=29) - 1)).sum() // 2) for v in cl.values())
    out = [len(sizes), np.mean(sizes), (sizes >= 3).sum(), sizes[sizes >= 2].sum(), eqc]
    for W in (4, 6):
        e0, t0, mu, sd = blind_ioc(words, W, perms=40)
        # purity: share of same-class pairs (blind class) that truly share an alphabet
        Lw = np.array([len(x) for x in words]); ev = np.flatnonzero(beta == 0)
        same = tot = 0
        for j in range(5):
            groups = {}
            for wi in ev:
                if len(words[wi]) > j and ids[wi] is not None: groups.setdefault(wi // W, []).append(ids[wi][j])
            for v in groups.values():
                for a in range(len(v)):
                    for b in range(a + 1, len(v)): tot += 1; same += v[a] == v[b]
        out += [(e0 - mu) / sd, 29 * e0 / t0, same / max(tot, 1)]
    stats.append(out)
    print(f"  planted {s}: oracle classes {out[0]} (mean size {out[1]:.2f}, size>=3: {out[2]}, runes in classes of 2+: {out[3]}, cipher-equal pairs inside true classes {out[4]})"
          f"   blind W=4 z {out[5]:+.2f} IoCx29 {out[6]:.3f} purity {out[7]:.3f}   W=6 z {out[8]:+.2f} IoCx29 {out[9]:.3f} purity {out[10]:.3f}", flush=True)
S = np.array(stats, float)
print("planted mean: blind W=4 z %.2f +- %.2f, purity %.3f;  W=6 z %.2f +- %.2f, purity %.3f" % (S[:, 5].mean(), S[:, 5].std(), S[:, 7].mean(), S[:, 8].mean(), S[:, 8].std(), S[:, 10].mean()))
print("reading: under the model, a substitution solver on a blind class sees mostly pairs that do NOT share an alphabet (1 - purity); "
      "English-like IoC inside a class would need purity near 1.")
