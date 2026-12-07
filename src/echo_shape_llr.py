"""Where inside the even-sum words do the five-apart echoes sit, and which reading predicts that better?
  A  real words: every printed word is one English word of that length (rune spelling); the pair (j, j+5)
     is equal as often as in English words of that length at that place.
  B  running text cut into pieces: the printed words are consecutive pieces of English running text with
     the printed lengths; the pair (j, j+5) is equal as often as two letters five apart in running text
     (inside one piece), whatever the place.
Both are scaled to the observed total (the share of words that follow the cycle is free), so only the SHAPE
over (length, place) cells is compared: Poisson log-likelihood ratio B against A.
Calibration: the same statistic for English enciphered both ways (planted A, planted B), 400 times each.
Output: echo_shape_llr.txt"""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK, agx_lib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Ly = CK.layout(); c = Ly["c"].astype(int); n = len(c); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; ws = np.add.reduceat(c, first); beta = ws % 2
tok = agx_lib.english_tokens()
LMAX = 14


def cells(words):
    """counts (eq, tot) per (length, place) from a list of index arrays"""
    eq = np.zeros((LMAX + 1, LMAX), int); tot = np.zeros((LMAX + 1, LMAX), int)
    for x in words:
        l = len(x)
        if l < 6 or l > LMAX:
            continue
        for j in range(l - 5):
            tot[l, j] += 1; eq[l, j] += x[j] == x[j + 5]
    return eq, tot


def llr(eq, tot, rA, rB):
    """Poisson LLR of shape B against shape A, both scaled to the observed total"""
    m = tot > 0
    eA = tot[m] * rA[m]; eB = tot[m] * rB[m]; o = eq[m]
    eA = eA * o.sum() / eA.sum(); eB = eB * o.sum() / eB.sum()
    return float((o * np.log(eB / eA)).sum())


if __name__ == "__main__":
    out = open(os.path.join(ROOT, "echo_shape_llr.txt"), "w", encoding="utf-8")

    def P(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); out.write(s + "\n"); out.flush()

    rng = np.random.default_rng(5)
    # rates under A: English words by length and place
    eqA, totA = cells(tok)
    rA = (eqA + 0.5) / (totA + 8.0)                       # light smoothing for thin cells
    # rates under B: running English text cut into pieces with the printed lengths
    stream = np.concatenate(tok)
    Lall = L.copy()

    def cut(start, lens):
        o = []; p = start
        for l in lens:
            o.append(stream[p:p + l]); p += l
        return o

    eqB = np.zeros_like(eqA); totB = np.zeros_like(totA)
    for t in range(60):
        s0 = int(rng.integers(0, len(stream) - Lall.sum() - 1))
        e, tt = cells(cut(s0, Lall)); eqB += e; totB += tt
    rB = (eqB + 0.5) / (totB + 8.0)
    P("rate of equal runes five apart, English, by place of the first rune (all lengths pooled):")
    P("  A real words:   " + ", ".join(f"{eqA[:, j].sum() / max(totA[:, j].sum(), 1) * 100:.1f} %" for j in range(6)))
    P("  B cut pieces:   " + ", ".join(f"{eqB[:, j].sum() / max(totB[:, j].sum(), 1) * 100:.1f} %" for j in range(6)))
    ev = [c[first[i]:first[i] + L[i]] for i in range(len(L)) if beta[i] == 0]
    od = [c[first[i]:first[i] + L[i]] for i in range(len(L)) if beta[i] == 1]
    eqT, totT = cells(ev)
    P("  the text, even: " + ", ".join(f"{eqT[:, j].sum()}/{totT[:, j].sum()}" for j in range(6)))
    eA = totT * rA; eB_ = totT * rB
    sA = eqT.sum() / eA.sum(); sB = eqT.sum() / eB_.sum()
    P("  expected by place, A scaled: " + ", ".join(f"{eA[:, j].sum() * sA:.1f}" for j in range(6)))
    P("  expected by place, B scaled: " + ", ".join(f"{eB_[:, j].sum() * sB:.1f}" for j in range(6)))
    P("  by length 6..14, the text:   " + ", ".join(f"{eqT[l].sum()}" for l in range(6, LMAX + 1)))
    P("  by length, A scaled:         " + ", ".join(f"{eA[l].sum() * sA:.1f}" for l in range(6, LMAX + 1)))
    P("  by length, B scaled:         " + ", ".join(f"{eB_[l].sum() * sB:.1f}" for l in range(6, LMAX + 1)))
    obs = llr(eqT, totT, rA, rB)
    P(f"\nlog-likelihood ratio, cut pieces against real words (shape only): {obs:+.2f}  (factor {np.exp(obs):.1f})")
    # the same statistic by place only and by length only
    def llr_marg(eq, tot, axis):
        o = eq.sum(axis); a = (tot * rA).sum(axis); b = (tot * rB).sum(axis); m = (a > 0) & (b > 0)
        a = a[m] * o[m].sum() / a[m].sum(); b = b[m] * o[m].sum() / b[m].sum()
        return float((o[m] * np.log(b / a)).sum())
    P(f"  by place only {llr_marg(eqT, totT, 0):+.2f}; by length only {llr_marg(eqT, totT, 1):+.2f}")

    # calibration: plant A and B with the printed lengths of the even-sum words
    bylen = {}
    for x in tok:
        bylen.setdefault(len(x), []).append(x)
    evL = np.array([len(x) for x in ev])
    resA = []; resB = []; mA = []; mB = []
    for t in range(400):
        wa = [bylen[l][int(rng.integers(len(bylen[l])))] for l in evL if l in bylen]
        e, tt = cells(wa); resA.append(llr(e, tt, rA, rB)); mA.append(llr_marg(e, tt, 0))
        s0 = int(rng.integers(0, len(stream) - Lall.sum() - 1)); pcs = cut(s0, Lall)
        wb = [pcs[i] for i in range(len(L)) if beta[i] == 0]
        e, tt = cells(wb); resB.append(llr(e, tt, rA, rB)); mB.append(llr_marg(e, tt, 0))
    resA = np.array(resA); resB = np.array(resB); mA = np.array(mA); mB = np.array(mB)
    P(f"\ncalibration, 400 texts each (full strength: every word echoes as English does; the text has the same total):")
    P(f"  planted real words: {resA.mean():+.2f} ± {resA.std():.2f}  (share above the text's value: {(resA >= obs).mean():.3f})")
    P(f"  planted cut pieces: {resB.mean():+.2f} ± {resB.std():.2f}  (share below the text's value: {(resB <= obs).mean():.3f})")
    P(f"  by place only: real words {mA.mean():+.2f} ± {mA.std():.2f}; cut pieces {mB.mean():+.2f} ± {mB.std():.2f}")
    # odd-sum words for comparison (no echo there: only chance pairs)
    eqO, totO = cells(od)
    P("\nodd-sum words by place: " + ", ".join(f"{eqO[:, j].sum()}/{totO[:, j].sum()}" for j in range(6)))
