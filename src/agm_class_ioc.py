"""Rune statistics by parity class: IoC x29 of all runes in even / odd words (bootstrap null: words drawn
with replacement from both classes), per-place IoC, and doubles across word boundaries by the parity of
the left and right word (the no-doubles rule must act before or after the parity is fixed)."""
import sys, os; sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cumsum_key as CK
Ly = CK.layout(); c = Ly["c"].astype(int); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L)
beta = np.add.reduceat(c, first) % 2; rng = np.random.default_rng(41)
def ioc(v):
    h = np.bincount(v, minlength=29).astype(float); n = h.sum(); return 29 * (h * (h - 1)).sum() / (n * (n - 1))
words = [c[first[i]:first[i] + L[i]] for i in range(nw)]
for cls in (0, 1):
    v = np.concatenate([x for x, b in zip(words, beta) if b == cls])
    # null: shuffle the parity labels within each length (keeps parity constraint? no) -> use all words
    nl = []
    for _ in range(500):
        perm = rng.permutation(beta); nl.append(ioc(np.concatenate([x for x, b in zip(words, perm) if b == cls])))
    h = np.bincount(v, minlength=29)
    print(f"{'even' if cls==0 else 'odd'} words: {len(v)} runes, IoCx29 {ioc(v):.4f} (labels shuffled {np.mean(nl):.4f} ± {np.std(nl):.4f}); even runes {h[0::2].sum()} odd runes {h[1::2].sum()}")
    for p in range(5):
        vp = np.array([x[p] for x, b in zip(words, beta) if b == cls and len(x) > p]); print(f"   place {p}: n {len(vp)} IoCx29 {ioc(vp):.3f}")
# boundary doubles
t = np.zeros((2, 2)); n = np.zeros((2, 2))
for i in range(nw - 1):
    if Ly["sec"][first[i]] != Ly["sec"][first[i + 1]]: continue
    a, b = beta[i], beta[i + 1]; n[a, b] += 1; t[a, b] += words[i][-1] == words[i + 1][0]
print("doubles across word boundaries (left parity, right parity): " + "  ".join(f"{'EO'[a]}{'EO'[b]}: {int(t[a,b])}/{int(n[a,b])}" for a in (0, 1) for b in (0, 1)))
