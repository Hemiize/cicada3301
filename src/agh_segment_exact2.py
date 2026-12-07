"""Exact-place hot model: (1) MAP segments at penalty 4 with false-discovery estimate from 100 permuted texts;
(2) model comparison control: the difference log evidence(exact) - log evidence(mod 5) on texts with 13 planted
English stretches (12 words of the slot lengths) under a mod-5 key or an exact-place key, against the real text."""
import sys, os, math; sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agh_segment_exact import gain_exact, logZ
from agh_segcore import *

NN = int(sys.argv[1]) if len(sys.argv) > 1 else 100
G = seg_gains(gain_exact(EW)); segs = best_segments(G, 4.0)
nev = []
for r in range(NN): nev += [s[2] for s in best_segments(seg_gains(gain_exact(permute(EW))), 4.0)]
nev = np.array(nev)
print("exact-place model, MAP segments at penalty 4 nats; FDR = null segments per text with G >= x / real segments with G >= x")
for thr in (4, 5, 6, 8, 10):
    nr = sum(1 for s in segs if s[2] >= thr); nn = (nev >= thr).sum() / NN
    print(f"   G >= {thr:>2}: real {nr:3d}   null {nn:5.2f}   FDR {nn / max(nr, 1):.2f}")
for a, b, g in sorted(segs, key=lambda s: -s[2]):
    k0, k1 = ev[a], ev[b - 1]
    sents = sorted(set(int(wcl[k]) for k in ev[a:b]))
    print(f"\n* text words {k0}..{k1} (section {wsec[k0]}), {b - a} even-sum words, G = {g:.1f}, null per text >= this {(nev >= g).sum() / NN:.2f}, sentences {sents}")
    line = []
    for k in range(max(k0 - 3, 0), min(k1 + 4, nw)):
        sb = " |" if k + 1 < nw and wcl[k + 1] != wcl[k] else ""
        line.append(("[" if k == k0 else "") + ("" if beta[k] == 0 else "~") + wstr(WORDS[k]) + ("]" if k == k1 else "") + sb)
    print("   " + "  ".join(line))
sys.stdout.flush()

eng = english_words(); SRC = [x for x in (pspell(wd) for wd in eng["emerson"] + eng["mabinogion"]) if x]
print("\nmodel comparison: D = logZ(exact) - logZ(mod 5) (PEN 7)")
print(f"   real text: D = {logZ(seg_gains(gain_exact(EW))) - logZ(seg_gains(gain_matrix(EW))):+.2f}")
for model in ("M5", "EXACT"):
    ds = []
    for rep in range(4):
        words = list(EW)
        for s0 in rng.choice(np.arange(0, ne - 12, 24), 13, replace=False):
            st = int(rng.integers(0, len(SRC) - 500)); pool = [x for x in SRC[st:st + 500]]
            alph = [rng.permutation(N) for _ in range(P if model == "M5" else 16)]
            for s in range(s0, s0 + 12):
                cand = [x for x in pool if len(x) == len(EW[s])]
                if not cand: continue
                x = cand[0]; pool.remove(x)
                words[s] = tuple(int(alph[(q % P) if model == "M5" else q][v]) for q, v in enumerate(x))
        d = logZ(seg_gains(gain_exact(words))) - logZ(seg_gains(gain_matrix(words))); ds.append(d)
        print(f"   planted {model} rep {rep}: D = {d:+.2f}"); sys.stdout.flush()
    print(f"   planted {model}: D = {np.mean(ds):+.2f} ± {np.std(ds):.2f}")
