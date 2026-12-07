"""agp step 1+3: is English word-length order present in the unread text?  Key-free, calibrated.
Models (trained on Mabinogion + Blake + second half of Emerson, letter spelling; second run rune spelling):
  position lifts  P(len | first / second / second-last / last / one-word sentence) / P(len)
  bigram lifts    P(len2 | len1) / P(len2) inside a sentence
Applied to a target with the target's OWN length distribution (so the different histogram does not count).
Statistics: S_pos(g) = sum log(1 + g (r_i - 1)) over words at marked places, S_big(f) the same over neighbour pairs.
  g, f = fraction of places / pairs that carry the English pattern (1 = real order, 0 = exchangeable).
  MLE of g and f with a profile-likelihood 95 % interval; LLR at g = 1 (real order) against g = 0.
Targets: held-out English (first half of Emerson, samples with the unread text's size), the read LP pages,
the unread text; each against 1000 shuffles of its word lengths inside sections (and inside sentences)."""
import sys, os
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import agp_corpus as A

ROOT = A.ROOT; CAP = 12; OUT = []
rng = np.random.default_rng(20261207)
GRID = np.linspace(0, 1, 101)


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); OUT.append(s)


def binx(v):
    return np.minimum(np.asarray(v), CAP)


def pos_class(n):
    """class per place for a sentence of n words: 0 middle, 1 first, 2 second, 3 second-last, 4 last, 5 solo"""
    if n == 1: return [5]
    cl = [0] * n
    if n >= 4: cl[1] = 2; cl[n - 2] = 3
    elif n == 3: cl[1] = 3
    cl[0] = 1; cl[n - 1] = 4
    return cl


class Model:
    def __init__(self, sents_len):
        U = np.ones(CAP + 1) * 0.5; U[0] = 0
        P = np.ones((6, CAP + 1)) * 0.5; P[:, 0] = 0
        B = np.ones((CAP + 1, CAP + 1)) * 0.5; B[:, 0] = 0; B[0, :] = 0
        for s in sents_len:
            s = binx(s); cl = pos_class(len(s))
            for x, k in zip(s, cl):
                U[x] += 1; P[k, x] += 1
            for a, b in zip(s[:-1], s[1:]):
                B[a, b] += 1
        U = U / U.sum(); P = P / P.sum(1, keepdims=True)
        Bn = B / np.maximum(B.sum(1, keepdims=True), 1e-9)
        self.liftP = np.where(U > 0, P / np.where(U > 0, U, 1), 1); self.liftP[:, 0] = 1
        self.liftB = np.where(U[None, :] > 0, Bn / np.where(U > 0, U, 1)[None, :], 1); self.liftB[0, :] = 1; self.liftB[:, 0] = 1

    def ratios(self, sents_len, UT):
        """r for positional places and for pairs, using the target's distribution UT"""
        # adapted distributions: P_T,c(x) ∝ UT(x) liftP[c,x]
        PT = UT[None, :] * self.liftP; PT = PT / PT.sum(1, keepdims=True)
        BT = UT[None, :] * self.liftB; BT = BT / np.maximum(BT.sum(1, keepdims=True), 1e-12)
        rp = []; rb = []
        for s in sents_len:
            s = binx(s); cl = pos_class(len(s))
            for x, k in zip(s, cl):
                if k: rp.append(PT[k, x] / UT[x])
            for a, b in zip(s[:-1], s[1:]):
                rb.append(BT[a, b] / UT[b])
        return np.array(rp), np.array(rb)


def prof(r):
    S = np.log1p(GRID[:, None] * (r[None, :] - 1)).sum(1)
    k = int(np.argmax(S)); lo = GRID[S >= S[k] - 1.92]
    return GRID[k], lo.min(), lo.max(), S[-1]


def target_UT(sents_len):
    U = np.bincount(binx([x for s in sents_len for x in s]), minlength=CAP + 1).astype(float) + 0.5; U[0] = 0
    return U / U.sum()


def stats(M, sents_len):
    UT = target_UT(sents_len)
    rp, rb = M.ratios(sents_len, UT)
    g = prof(rp); f = prof(rb)
    return g, f


def shuffle_in(sents_len, groups):
    """shuffle lengths inside groups of sentences (list of lists of sentence indices), keep sentence sizes"""
    out = [list(s) for s in sents_len]
    for gidx in groups:
        pool = [x for i in gidx for x in sents_len[i]]; pool = list(rng.permutation(pool)); p = 0
        for i in gidx:
            n = len(sents_len[i]); out[i] = pool[p:p + n]; p += n
    return out


def simple(sents_len):
    last = np.array([s[-1] for s in sents_len if len(s) >= 2]); allw = np.array([x for s in sents_len for x in s])
    firstw = np.array([s[0] for s in sents_len if len(s) >= 2])
    return dict(last_mean=last.mean(), first_mean=firstw.mean(), all_mean=allw.mean(), last_short=(last <= 2).mean(),
                last_one=int((last == 1).sum()), n_s=len(last))


def report(name, M, sents_len, groups, nsh=1000):
    g, f = stats(M, sents_len)
    sh_g = []; sh_f = []; sh_S = []; sh_B = []; sim = []
    for _ in range(nsh):
        s2 = shuffle_in(sents_len, groups)
        g2, f2 = stats(M, s2); sh_g.append(g2[0]); sh_f.append(f2[0]); sh_S.append(g2[3]); sh_B.append(f2[3]); sim.append(simple(s2))
    sh_S = np.array(sh_S); sh_B = np.array(sh_B)
    sp = simple(sents_len)
    zl = (sp['last_mean'] - np.mean([d['last_mean'] for d in sim])) / np.std([d['last_mean'] for d in sim])
    zs = (sp['last_short'] - np.mean([d['last_short'] for d in sim])) / np.std([d['last_short'] for d in sim])
    say(f"  {name}: {sum(len(s) for s in sents_len)} words, {len(sents_len)} sentences")
    say(f"     position: g = {g[0]:.2f} [{g[1]:.2f}, {g[2]:.2f}], LLR(g=1) = {g[3]:+.1f} nats; shuffled LLR {sh_S.mean():+.1f} ± {sh_S.std():.1f} -> z {(g[3] - sh_S.mean()) / sh_S.std():+.1f}; shuffled g {np.mean(sh_g):.2f} ± {np.std(sh_g):.2f}")
    say(f"     bigram:   f = {f[0]:.2f} [{f[1]:.2f}, {f[2]:.2f}], LLR(f=1) = {f[3]:+.1f} nats; shuffled LLR {sh_B.mean():+.1f} ± {sh_B.std():.1f} -> z {(f[3] - sh_B.mean()) / sh_B.std():+.1f}; shuffled f {np.mean(sh_f):.2f} ± {np.std(sh_f):.2f}")
    say(f"     last word mean {sp['last_mean']:.2f} (all {sp['all_mean']:.2f}, first {sp['first_mean']:.2f}; z {zl:+.1f}); last word 1-2 long {sp['last_short']:.3f} (z {zs:+.1f}); sentences ending in a 1-long word: {sp['last_one']} of {sp['n_s']}")
    return dict(g=g, f=f, zS=(g[3] - sh_S.mean()) / sh_S.std(), zB=(f[3] - sh_B.mean()) / sh_B.std())


def chunk(sents, nwords, start):
    out = []; n = 0; i = start
    while n < nwords and i < len(sents):
        out.append(sents[i]); n += len(sents[i]); i += 1
    return out


def main():
    E = A.english("emerson"); half = len(E) // 2
    mab = A.english("mabinogion"); bl = A.english("blake")
    U = A.unread(); L = U['L']
    us = [[int(L[k]) for k in s] for s in U['sents']]
    usec = [int(U['wsec'][s[0]]) for s in U['sents']]
    groups_sec = [[i for i in range(len(us)) if usec[i] == q] for q in sorted(set(usec))]
    groups_sent = [[i] for i in range(len(us))]
    R = A.read_pages()
    for key in ("ll", "rl"):
        train = [[t[key] for t in s] for s in mab + bl + E[half:]]
        M = Model(train)
        say(f"\n=== spelling {'letters' if key == 'll' else 'runes'}: model from {sum(len(s) for s in train)} words ===")
        say(" held-out Emerson (first half), chunks of about 2,896 words, shuffled inside 'sections' of 300 words:")
        res = []
        for st in (0, 400, 800, 1200):
            ch = [[t[key] for t in s] for s in chunk(E[:half], 2896, st)]
            gr = []; cur = []; n = 0
            for i, s in enumerate(ch):
                cur.append(i); n += len(s)
                if n > 300: gr.append(cur); cur = []; n = 0
            if cur: gr.append(cur)
            res.append(report(f"Emerson from sentence {st}", M, ch, gr, nsh=300))
        say(" the same chunk with its words shuffled inside sentences (planted 'changed order'):")
        ch = [[t[key] for t in s] for s in chunk(E[:half], 2896, 0)]
        report("Emerson shuffled in sentences", M, shuffle_in(ch, [[i] for i in range(len(ch))]), [[i] for i in range(len(ch))], nsh=300)
        rp = [[t['rl' if key == 'rl' else 'll'] for t in s] for s in R]
        report("read LP pages", M, rp, [list(range(len(rp)))], nsh=1000)
        say(" unread text (the rune count of each printed word):")
        report("unread, null = shuffle inside sections", M, us, groups_sec, nsh=1000)
        report("unread, null = shuffle inside sentences", M, us, groups_sent, nsh=1000)
        # by section
        for q, gq in zip(sorted(set(usec)), groups_sec):
            sub = [us[i] for i in gq]
            g, f = stats(M, sub)
            say(f"     section {q}: {sum(len(s) for s in sub)} words, g {g[0]:.2f} [{g[1]:.2f},{g[2]:.2f}] LLR {g[3]:+.1f}; f {f[0]:.2f} [{f[1]:.2f},{f[2]:.2f}] LLR {f[3]:+.1f}")
    open(os.path.join(ROOT, "agp_order.txt"), "w", encoding="utf-8").write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
