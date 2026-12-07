"""Task 1b: posterior of hot membership per even-sum word (forward-backward over all segmentations,
prior: log odds -PEN per hot segment), sharpness of boundaries, per-word evidence inside the top
segments, and whether boundaries fall on sentence ends.  Null: permuted even-sum words (same length slots)."""
import sys, os; sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agh_segcore import *
from scipy.special import logsumexp

PEN = float(sys.argv[1]) if len(sys.argv) > 1 else 4.0


def posterior(G):
    n = G.shape[0]; Lm = G.shape[1] - 1
    F = np.full(n + 1, -np.inf); F[0] = 0.0
    for b in range(1, n + 1):
        terms = [F[b - 1]]
        for l in range(2, Lm + 1):
            a = b - l
            if a < 0: break
            if np.isfinite(G[a, l]): terms.append(F[a] + G[a, l] - PEN)
        F[b] = logsumexp(terms)
    B = np.full(n + 1, -np.inf); B[n] = 0.0
    for a in range(n - 1, -1, -1):
        terms = [B[a + 1]]
        for l in range(2, Lm + 1):
            b = a + l
            if b > n: break
            if np.isfinite(G[a, l]): terms.append(G[a, l] - PEN + B[b])
        B[a] = logsumexp(terms)
    Z = F[n]; ph = np.zeros(n); pstart = np.zeros(n); pend = np.zeros(n)
    for a in range(n):
        for l in range(2, Lm + 1):
            b = a + l
            if b > n: break
            if not np.isfinite(G[a, l]): continue
            pr = np.exp(F[a] + G[a, l] - PEN + B[b] - Z)
            ph[a:b] += pr; pstart[a] += pr; pend[b - 1] += pr
    return ph, pstart, pend, Z


Gm = gain_matrix(EW); G = seg_gains(Gm)
ph, ps, pe, Z = posterior(G)
evcl = wcl[ev]
# sentence-restricted
Gs = G.copy()
for a in range(ne):
    for l in range(2, G.shape[1]):
        if a + l - 1 < ne and evcl[a + l - 1] != evcl[a]: Gs[a, l:] = -np.inf; break
_, _, _, Zs = posterior(Gs)
segs = best_segments(G, PEN); segs_s = best_segments(Gs, PEN)
print(f"log evidence of the whole text against all-cold: free segments {Z:.2f} nats, segments inside one sentence {Zs:.2f}")
print(f"expected number of hot even-sum words: {ph.sum():.1f}")
nulls = []; nullZ = []; nullZs = []
for r in range(40):
    W2 = permute(EW); G2 = seg_gains(gain_matrix(W2)); p2, _, _, z2 = posterior(G2); nulls.append(p2.sum()); nullZ.append(z2)
    G2s = G2.copy();
    for a in range(ne):
        for l in range(2, G2.shape[1]):
            if a + l - 1 < ne and evcl[a + l - 1] != evcl[a]: G2s[a, l:] = -np.inf; break
    nullZs.append(posterior(G2s)[3])
print(f"null (40 permutations): log evidence {np.mean(nullZ):.2f} ± {np.std(nullZ):.2f} (largest {np.max(nullZ):.2f}); inside one sentence {np.mean(nullZs):.2f} ± {np.std(nullZs):.2f}; expected hot words {np.mean(nulls):.1f} ± {np.std(nulls):.1f}")
dd = np.array(nullZ) - np.array(nullZs)
print(f"loss from restricting segments to one sentence: real {Z - Zs:.2f}, null {dd.mean():.2f} ± {dd.std():.2f}")
print("   (note: the permutation also moves words across sentences, so 'inside one sentence' on the null is the same restriction on random words)")
# sentence ends at boundaries
gap_cross = np.array([evcl[i + 1] != evcl[i] for i in range(ne - 1)])
print(f"\nfraction of gaps between neighbouring even-sum words that cross a sentence end: {gap_cross.mean():.3f}")
inner = []; edges = []
for a, b, g in segs:
    if g < 4.5: continue
    inner += list(gap_cross[a:b - 1]); edges += [gap_cross[a - 1] if a > 0 else True, gap_cross[b - 1] if b - 1 < ne - 1 else True]
print(f"MAP segments with G >= 4.5: gaps inside crossing a sentence end {np.mean(inner):.3f} ({sum(inner)} of {len(inner)}); the gap just outside each edge {np.mean(edges):.3f} ({sum(edges)} of {len(edges)})")
print(f"sentence-restricted MAP: {len(segs_s)} segments, G: " + ", ".join(f"{ev[a]}-{ev[b - 1]}: {g:.1f}" for a, b, g in sorted(segs_s, key=lambda s: -s[2])))

print("\n=== top segments: per even-sum word P(hot), P(start here), P(end here), gain of the word given the segment words before it ===")
for a, b, g in sorted(segs, key=lambda s: -s[2])[:9]:
    lo, hi = max(a - 4, 0), min(b + 4, ne)
    print(f"\nsegment text words {ev[a]}..{ev[b - 1]} (section {wsec[ev[a]]}), G = {g:.1f}")
    for e in range(lo, hi):
        inseg = a <= e < b
        gw = Gm[e, e - a] if inseg and e > a else 0.0
        sb = "  | sentence end after" if e + 1 < ne and evcl[e + 1] != evcl[e] else ""
        print(f"   {'*' if inseg else ' '} {ev[e]:5d} {wstr(EW[e]):28s} P(hot) {ph[e]:.2f}  start {ps[e]:.2f}  end {pe[e]:.2f}  word gain {gw:+.2f}{sb}")

# list of all regions with P(hot) > 0.5
print("\n=== regions with P(hot) > 0.5 (posterior over all segmentations) ===")
on = ph > 0.5; i = 0
while i < ne:
    if on[i]:
        j = i
        while j + 1 < ne and on[j + 1]: j += 1
        print(f"   text words {ev[i]}..{ev[j]} (section {wsec[ev[i]]}), {j - i + 1} even-sum words, mean P(hot) {ph[i:j + 1].mean():.2f}, max G of a segment inside {max([G[x, y - x] for x in range(i, j + 1) for y in range(x + 2, min(j + 2, x + G.shape[1]))], default=0.0):.1f}")
        i = j + 1
    else: i += 1
on = ph > 0.3
print(f"words with P(hot) > 0.3: {on.sum()}, > 0.5: {(ph > 0.5).sum()}, > 0.8: {(ph > 0.8).sum()}")
