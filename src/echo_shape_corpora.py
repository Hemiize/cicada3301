"""Robustness of echo_shape_llr.py: the same shape test (cut pieces against real words) with the English model
taken from several corpora, in rune spelling (digraph runes, as the read pages are written) and in letter
spelling.  Cross-calibration: texts planted from corpus X as real words are scored with the rates of corpus Y,
because the true plaintext is not the corpus the model was built from.
Output: echo_shape_corpora.txt"""
import sys, os, re
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
from words2 import rune_spell, plain_spell, text_words
import echo_shape_llr as E

ROOT = E.ROOT; L = E.L; beta = E.beta; c = E.c; first = E.first
SRC = [("Emerson", "data/texts/emerson_essays1.txt"), ("Mabinogion", "downloads/mabinogion/pg5160.txt"),
       ("King James Bible", "downloads/kjv_bible/pg10.txt"), ("read pages", "data/lp_translation.txt")]
for d in ("blake_marriage", "blake_songs"):
    p = os.path.join(ROOT, "downloads", d)
    for f in sorted(os.listdir(p)):
        if f.endswith(".txt"):
            SRC.append(("Blake " + d[6:], "downloads/" + d + "/" + f))


def toks(path, spell, cap=400000):
    o = []
    for x in text_words(os.path.join(ROOT, path))[:cap]:
        try:
            y = spell(x)
        except Exception:
            continue
        if 0 < len(y) <= 14:
            o.append(np.array(y))
    return o


def model(tk, rng):
    eqA, totA = E.cells(tk); rA = (eqA + 0.5) / (totA + 8.0)
    stream = np.concatenate(tk); need = int(L.sum())
    eqB = np.zeros_like(eqA); totB = np.zeros_like(totA); reps = max(4, min(60, 4 * len(stream) // need))
    for t in range(reps):
        s0 = int(rng.integers(0, max(1, len(stream) - need - 1))); p = s0; pcs = []
        for l in L:
            pcs.append(stream[p:p + l]); p += l
        e, tt = E.cells(pcs); eqB += e; totB += tt
    rB = (eqB + 0.5) / (totB + 8.0)
    return rA, rB


if __name__ == "__main__":
    out = open(os.path.join(ROOT, "echo_shape_corpora.txt"), "w", encoding="utf-8")

    def P(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); out.write(s + "\n"); out.flush()

    rng = np.random.default_rng(11)
    ev = [c[first[i]:first[i] + L[i]] for i in range(len(L)) if beta[i] == 0]
    evL = np.array([len(x) for x in ev]); eqT, totT = E.cells(ev)
    for spname, spell in (("rune spelling", rune_spell), ("letter spelling", plain_spell)):
        P(f"\n=== {spname}")
        TK = {}; MD = {}
        for nm, pth in SRC:
            tk = toks(pth, spell)
            if len(tk) < 3000:
                P(f"  ({nm}: only {len(tk)} words, skipped)"); continue
            TK[nm] = tk; MD[nm] = model(tk, rng)
        for nm in TK:
            rA, rB = MD[nm]; tk = TK[nm]
            eq, tot = E.cells(tk)
            pl = ", ".join(f"{eq[:, j].sum() / max(tot[:, j].sum(), 1) * 100:.1f}" for j in range(5))
            n6 = sum(1 for x in tk if len(x) >= 6)
            obs = E.llr(eqT, totT, rA, rB)
            eA = totT * rA; sA = eqT.sum() / eA.sum()
            P(f"  model {nm} ({len(tk)} words, {n6} of six runes or more; echo by place {pl} %): the text {obs:+.2f}; real words predict by place "
              + ", ".join(f"{eA[:, j].sum() * sA:.1f}" for j in range(4)) + f"; unscaled total {eA.sum():.1f}")
            # cross-calibration
            for src in TK:
                bylen = {}
                for x in TK[src]:
                    bylen.setdefault(len(x), []).append(x)
                r = []
                for t in range(300):
                    wa = [bylen[l][int(rng.integers(len(bylen[l])))] for l in evL if l in bylen and len(bylen[l]) > 0]
                    e, tt = E.cells(wa); r.append(E.llr(e, tt, rA, rB))
                r = np.array(r)
                P(f"      real words planted from {src}: {r.mean():+.2f} ± {r.std():.2f}; share at or above the text {(r >= obs).mean():.3f}")
