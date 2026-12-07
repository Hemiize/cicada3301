"""Task 1: likelihood segmentation of the even-sum word sequence into cold and hot segments.
cold: every word has its own five place alphabets (keeps the inner five-apart echo of every even-sum word);
hot : one set of five place alphabets (place mod 5) shared by all words of the segment.
Both are Polya (Dirichlet-multinomial) predictive models with concentration alpha per place class,
fitted on English in letter spelling, so the gain G(a, b) = log L_hot - log L_cold of a segment counts only
agreement BETWEEN words.  Best segmentation by dynamic programming with a penalty per hot segment.
Null: even-sum words permuted among even-sum slots of the same length; planted control: English under five
random alphabets put into the real sequence."""
import sys, os; sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, math
from agh_common import *

GMAX = 40       # longest hot segment in even-sum words
rng = np.random.default_rng(2026)

# ---------- alpha from English ----------
eng = english_words()
ENG = [x for x in (pspell(wd) for wd in eng["emerson"] + eng["mabinogion"]) if x]


def polya_seg_ll(words, alpha):
    """log L of words under shared place alphabets (sum over classes)"""
    tot = 0.0
    cnt = [dict() for _ in range(P)]; n = [0] * P
    for x in words:
        for q, v in enumerate(x):
            t = q % P; tot += np.log(cnt[t].get(v, 0) + alpha[t] / N) - np.log(n[t] + alpha[t])
            cnt[t][v] = cnt[t].get(v, 0) + 1; n[t] += 1
    return tot


def fit_alpha():
    grid = np.exp(np.linspace(np.log(0.5), np.log(200), 60)); best = []
    segs = []
    for _ in range(400):
        s = rng.integers(0, len(ENG) - 40); ws_ = [x for x in ENG[s:s + 30] if rng.random() < 0.5][:12]; segs.append(ws_)
    for t in range(P):
        ll = []
        for a in grid:
            al = [1e9] * P; al[t] = a           # alpha huge for other classes -> flat, irrelevant
            ll.append(sum(polya_seg_ll(sg, al) for sg in segs))
        best.append(grid[int(np.argmax(ll))])
    return np.array(best)


ALPHA = fit_alpha()
print("alpha per place class (fitted on English, segments of 12 words):", np.round(ALPHA, 2)); sys.stdout.flush()


# ---------- gain matrix ----------
def gain_matrix(words, alpha=ALPHA, gmax=GMAX):
    """Gain[e, g] = sum over runes of word e of [log pred given words e-g..e-1 + own earlier runes] - [log pred given own earlier runes]"""
    ne_ = len(words); Gm = np.zeros((ne_, gmax + 1))
    for e in range(ne_):
        x = words[e]
        for q, v in enumerate(x):
            t = q % P; a = alpha[t]
            ns = sum(1 for q2 in range(t, q, P) if x[q2] == v); nt = len(range(t, q, P))
            base = math.log(ns + a / N) - math.log(nt + a)
            n_s, n_t = ns, nt
            for g in range(1, gmax + 1):
                if e - g < 0: break
                y = words[e - g]
                for q2 in range(t, len(y), P):
                    n_t += 1; n_s += (y[q2] == v)
                Gm[e, g] += math.log(n_s + a / N) - math.log(n_t + a) - base
    return Gm


def seg_gains(Gm):
    """G[a, l] = gain of the hot segment of words a .. a+l-1 (l = 1..GMAX+1)"""
    ne_, gm1 = Gm.shape; G = np.full((ne_, gm1 + 1), -np.inf)
    for a in range(ne_):
        s = 0.0; G[a, 1] = 0.0
        for l in range(2, gm1 + 1):
            e = a + l - 1
            if e >= ne_: break
            s += Gm[e, l - 1]; G[a, l] = s
    return G


def best_segments(G, pen):
    ne_ = G.shape[0]; best = np.zeros(ne_ + 1); back = [None] * (ne_ + 1)
    for b in range(1, ne_ + 1):
        best[b] = best[b - 1]; back[b] = None
        for l in range(2, G.shape[1]):
            a = b - l
            if a < 0: break
            v = best[a] + G[a, l] - pen
            if v > best[b]: best[b] = v; back[b] = (a, l)
    segs = []; b = ne_
    while b > 0:
        if back[b] is None: b -= 1
        else:
            a, l = back[b]; segs.append((a, b, G[a, l])); b = a
    return segs[::-1]


def trim(G, a, b):
    """best sub-segment inside [a, b): most gain"""
    bestv, ba, bb = -1e9, a, b
    for x in range(a, b):
        for y in range(x + 2, b + 1):
            if y - x < G.shape[1] and G[x, y - x] > bestv: bestv, ba, bb = G[x, y - x], x, y
    return ba, bb, bestv


Ls = np.array([len(x) for x in EW])


def permute(words):
    out = list(words)
    for l in np.unique(Ls):
        ix = np.flatnonzero(Ls == l); p = rng.permutation(ix)
        for i, j in zip(ix, p): out[i] = words[j]
    return out


PEN = float(sys.argv[1]) if len(sys.argv) > 1 else 4.0
NNULL = int(sys.argv[2]) if len(sys.argv) > 2 else 100

Gm = gain_matrix(EW); G = seg_gains(Gm)
segs = best_segments(G, PEN)
print(f"\nreal text: {len(segs)} hot segments at penalty {PEN} nats")
np.save(os.path.join(ROOT, "agh_segment_G.npy"), G)

# null
null_ev = []; null_n = []
for r in range(NNULL):
    Gn = seg_gains(gain_matrix(permute(EW))); sn = best_segments(Gn, PEN)
    null_ev += [s[2] for s in sn]; null_n.append(len(sn))
    if r % 10 == 9: print(f"   null {r + 1}: segments {np.mean(null_n):.1f}"); sys.stdout.flush()
null_ev = np.array(null_ev)
print(f"null: hot segments per text {np.mean(null_n):.1f} ± {np.std(null_n):.1f}")
print("evidence threshold: real segments / null mean per text / FDR")
for thr in (4, 6, 8, 10, 12, 15, 20, 25, 30):
    nr = sum(1 for s in segs if s[2] >= thr); nn = (null_ev >= thr).sum() / NNULL
    print(f"   G >= {thr:>2}: real {nr:3d}   null {nn:6.2f}   FDR {nn / max(nr, 1):.2f}")
sys.stdout.flush()


def describe(a, b, g):
    k0, k1 = ev[a], ev[b - 1]
    sents = sorted(set(int(wcl[k]) for k in ev[a:b]))
    nn = sum(1 for s in null_ev if s >= g) / NNULL
    print(f"\n* even words {a}..{b - 1} = text words {k0}..{k1} (section {wsec[k0]}), {b - a} even-sum words, G = {g:.1f} nats, null segments per text with G >= this: {nn:.2f}; sentences {sents}")
    lo = k0 - 3; hi = k1 + 4
    line = []
    for k in range(max(lo, 0), min(hi, nw)):
        tag = "" if beta[k] == 0 else "~"
        mark = "[" if k == k0 else ""
        mark2 = "]" if k == k1 else ""
        sb = " |" if k + 1 < nw and wcl[k + 1] != wcl[k] else ""
        line.append(f"{mark}{tag}{wstr(WORDS[k])}{mark2}{sb}")
    print("   " + "  ".join(line) + "   (~ = odd-sum word, | = sentence end)")


print("\n=== segments (sorted by evidence) ===")
for a, b, g in sorted(segs, key=lambda s: -s[2]):
    describe(a, b, g)

# planted control
print("\n=== planted control: English (letter spelling, ~half the words kept) under five random place alphabets, put into the real sequence ===")
for size in (4, 6, 8, 10, 15):
    found = []; gains = []
    for rep in range(30):
        words = list(EW); s = int(rng.integers(0, ne - size))
        st = int(rng.integers(0, len(ENG) - 200)); src = [x for x in ENG[st:st + 200] if rng.random() < 0.5]
        perms = [rng.permutation(N) for _ in range(P)]
        pl = [tuple(int(perms[q % P][v]) for q, v in enumerate(x)) for x in src[:size]]
        words[s:s + size] = pl
        Gp = seg_gains(gain_matrix(words)); sp = best_segments(Gp, PEN)
        hit = [x for x in sp if x[0] < s + size and x[1] > s]
        found.append(len(hit) > 0); gains.append(max([x[2] for x in hit], default=0.0))
    print(f"   {size:2d} planted words: found {np.mean(found) * 100:.0f} %, evidence of the overlapping segment {np.mean(gains):.1f} ± {np.std(gains):.1f} (median {np.median(gains):.1f})"); sys.stdout.flush()
