"""agp step 2: concrete word reorderings, scored key-free with an English word-length bigram model
(sentence-agnostic, trained on continuous Mabinogion + Blake + second half of Emerson, letter spelling).
Each candidate is a reading order of the printed words; score = LLR(f=1) of the bigram mixture and MLE f.
Families (unit = sentence / line / section / whole text where it applies):
  identity; reversed; boustrophedon by line; reversed inside lines; columns over lines (printed line word counts,
  blocks of B lines, both directions); k piles (rail fence over words, both directions, k = 2..12);
  every k-th word (decimation, k = 2..24 coprime to the unit size).
Planted control: Emerson lengths in natural order put into the unread layout (same sections, lines, sentences),
printed with the forward transform; the scan must put the correct inverse on top with f near 1.
Multiplicity: the largest LLR over all variants is compared with the largest over the same variants on
1000 / 200 copies of the unread text shuffled inside sections."""
import sys, os
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import agp_corpus as A

rng = np.random.default_rng(3); OUT = []; CAP = 12
GRID = np.linspace(0, 1, 101)


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); OUT.append(s)


def train():
    E = A.english("emerson"); half = len(E) // 2
    seq = [min(t["ll"], CAP) for s in A.english("mabinogion") + A.english("blake") + E[half:] for t in s]
    seq = np.array(seq)
    U = np.bincount(seq, minlength=CAP + 1).astype(float) + .5; U[0] = 0; U /= U.sum()
    B = np.ones((CAP + 1, CAP + 1)) * .5; np.add.at(B, (seq[:-1], seq[1:]), 1); B[0, :] = 0; B[:, 0] = 0
    B = B / np.maximum(B.sum(1, keepdims=True), 1e-9)
    lift = np.where(U[None, :] > 0, B / np.where(U > 0, U, 1)[None, :], 1); lift[0, :] = 1; lift[:, 0] = 1
    held = np.array([min(t["ll"], CAP) for s in E[:half] for t in s])
    return lift, held


class Scorer:
    def __init__(self, lift, lens):
        x = np.minimum(lens, CAP)
        UT = np.bincount(x, minlength=CAP + 1).astype(float) + .5; UT[0] = 0; UT /= UT.sum()
        BT = UT[None, :] * lift; BT = BT / BT.sum(1, keepdims=True)
        self.R = BT / UT[None, :]; self.R[0, :] = 1; self.x = x

    def score(self, order):
        xs = self.x[order]; r = self.R[xs[:-1], xs[1:]]
        S = np.log1p(GRID[:, None] * (r[None, :] - 1)).sum(1)
        return S[-1], GRID[int(np.argmax(S))]


def units(lab):
    """list of index arrays, one per run of equal labels"""
    out = []; s = 0
    for i in range(1, len(lab) + 1):
        if i == len(lab) or lab[i] != lab[i - 1]:
            out.append(np.arange(s, i)); s = i
    return out


def apply_units(us, fn):
    return np.concatenate([u[fn(len(u))] for u in us])


def piles(n, k):        # printed = pile 0 + pile 1 + ...; returns reading order recovering plaintext from printed
    order_plain_to_printed = np.concatenate([np.arange(j, n, k) for j in range(k)])   # printed[i] = plain[o[i]]
    inv = np.empty(n, int); inv[order_plain_to_printed] = np.arange(n); return inv


def piles_rev(n, k):
    o = np.concatenate([np.arange(j, n, k) for j in range(k)]); return o


def decim(n, k):
    return (np.arange(n) * k) % n


def columns(line_counts, inverse):
    """words in rows (line word counts), read column-wise. returns order (printed index list in plaintext order)"""
    n = sum(line_counts); starts = np.r_[0, np.cumsum(line_counts)[:-1]]
    colread = [starts[r] + j for j in range(max(line_counts)) for r in range(len(line_counts)) if j < line_counts[r]]
    colread = np.array(colread)
    if inverse:
        return colread
    inv = np.empty(n, int); inv[colread] = np.arange(n); return inv


def variants(lay):
    """dict name -> reading order (array of printed word indices).  lay: wsec, wln, wcl arrays"""
    nw = len(lay["wsec"]); V = {}
    us_sec = units(lay["wsec"]); us_ln = units(lay["wln"]); us_cl = units(lay["wcl"])
    whole = [np.arange(nw)]
    V["identity"] = np.arange(nw)
    for nm, us in (("sentence", us_cl), ("line", us_ln), ("section", us_sec), ("whole", whole)):
        V[f"reverse in {nm}"] = apply_units(us, lambda n: np.arange(n)[::-1])
    # boustrophedon: reverse every second line
    V["boustrophedon by line"] = np.concatenate([u[::-1] if i % 2 else u for i, u in enumerate(us_ln)])
    V["boustrophedon by line (odd)"] = np.concatenate([u if i % 2 else u[::-1] for i, u in enumerate(us_ln)])
    # columns over lines, blocks of B lines inside a section
    for B in (4, 6, 8, 10, 12, 14, 16, 20, 1000):
        for inv in (False, True):
            order = []
            for su in us_sec:
                lines = [u for u in us_ln if u[0] >= su[0] and u[-1] <= su[-1]]
                for b in range(0, len(lines), B):
                    blk = lines[b:b + B]; cnt = [len(u) for u in blk]; base = blk[0][0]
                    order.append(base + columns(cnt, inv))
            V[f"columns over lines, blocks {B if B < 1000 else 'section'}{' (inverse)' if inv else ''}"] = np.concatenate(order)
    for k in range(2, 13):
        for nm, us in (("sentence", us_cl), ("section", us_sec), ("whole", whole)):
            V[f"{k} piles in {nm}"] = apply_units(us, lambda n, k=k: piles(n, min(k, n)) if n > 1 else np.arange(n))
            V[f"{k} piles in {nm} (inverse)"] = apply_units(us, lambda n, k=k: piles_rev(n, min(k, n)) if n > 1 else np.arange(n))
    for k in range(2, 25):
        for nm, us in (("section", us_sec), ("whole", whole)):
            def f(n, k=k):
                if n < 2 or np.gcd(n, k) != 1: return np.arange(n)
                return decim(n, k)
            V[f"every {k}th word in {nm}"] = apply_units(us, f)
    for nm in V:
        assert len(V[nm]) == nw and len(set(V[nm].tolist())) == nw, nm
    return V


def main():
    lift, held = train()
    U = A.unread(); L = U["L"]
    lay = dict(wsec=U["wsec"], wln=U["wln"], wcl=U["wcl"])
    V = variants(lay); names = list(V)
    say(f"{len(names)} reading orders scanned")
    sc = Scorer(lift, L)
    res = {nm: sc.score(V[nm]) for nm in names}
    # null: shuffle inside sections, max over variants
    us_sec = units(U["wsec"])
    nulls = []; nullmax = []
    for t in range(300):
        perm = np.concatenate([rng.permutation(u) for u in us_sec])
        sc2 = Scorer(lift, L[perm])
        vals = [sc2.score(V[nm])[0] for nm in names]
        nulls.append(vals[0]); nullmax.append(max(vals))
    nulls = np.array(nulls); nullmax = np.array(nullmax)
    say(f"null (shuffled inside sections): LLR of one order {nulls.mean():+.1f} ± {nulls.std():.1f}; largest over all orders {nullmax.mean():+.1f} ± {nullmax.std():.1f} (max {nullmax.max():+.1f})")
    top = sorted(names, key=lambda nm: -res[nm][0])
    say("unread text, best 15 reading orders (LLR(f=1), MLE f, z against one-order null):")
    for nm in top[:15]:
        say(f"   {nm:45s} LLR {res[nm][0]:+7.1f}  f {res[nm][1]:.2f}  z {(res[nm][0] - nulls.mean()) / nulls.std():+.1f}")
    say(f"   identity: LLR {res['identity'][0]:+.1f}, f {res['identity'][1]:.2f}; share of null maxima >= best observed: {(nullmax >= res[top[0]][0]).mean():.3f}")
    # planted control: Emerson lengths in plaintext order, printed with the forward transform of each family
    say("\nplanted controls (Emerson letter lengths, 2,896 words, in the unread layout; printed = forward transform):")
    fams = [nm for nm in names if nm != "identity"]
    pick = [nm for nm in fams if any(s in nm for s in ("reverse in", "boustrophedon", "blocks 8", "blocks section", "3 piles", "7 piles", "12 piles", "every 5th", "every 13th"))]
    nmax_pl = []
    for nm in pick:
        st = int(rng.integers(0, len(held) - 3000))
        plain = held[st:st + len(L)]
        order = V[nm]                      # reading order: plain = printed[order]
        printed = np.empty(len(L), int); printed[order] = plain
        scp = Scorer(lift, printed)
        vals = {m: scp.score(V[m]) for m in names}
        best = max(names, key=lambda m: vals[m][0])
        say(f"   planted '{nm:40s}': correct order LLR {vals[nm][0]:+7.1f} f {vals[nm][1]:.2f}; identity LLR {vals['identity'][0]:+7.1f}; top of scan: '{best}'")
    open(os.path.join(A.ROOT, "agp_reorder.txt"), "w", encoding="utf-8").write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
