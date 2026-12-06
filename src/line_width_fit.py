"""Is the uneven first rune of the lines a typesetting effect?  If the lines were filled to a
fixed width with a font whose runes differ in width, (1) lines with narrow runes hold more
runes, and (2) the rune that did not fit any more - the first rune of the next line - is more
often a wide one.  Fit: sum of rune widths + separators = 1 for every full line (least squares)."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
N = 29
def lines_of(k):
    out = []; cur = []; seps = 0; other = 0
    for ch in S[k]:
        if ch in lp.RUNE_IDX: cur.append(lp.RUNE_IDX[ch])
        elif ch == chr(10):
            out.append((cur, seps, other)); cur = []; seps = 0; other = 0
        elif ch in "-.": seps += 1
        elif ch in "/%&": pass
        else: other += 1
    out.append((cur, seps, other))
    return out
for label, secs in (("unsolved sections 7-15", range(7, 16)), ("solved sections", [0, 1, 2, 3, 4, 5, 6, 16, 17])):
    L = [l for k in secs for l in lines_of(k)]
    # full lines: followed by another line with runes, no digits, at least 17 runes
    full = [i for i in range(len(L) - 1) if len(L[i][0]) >= 17 and L[i][2] == 0 and len(L[i + 1][0]) > 0]
    X = np.zeros((len(full), N + 1))
    for r, i in enumerate(full):
        X[r, :N] = np.bincount(L[i][0], minlength=N); X[r, N] = L[i][1]
    w, res, rk, sv = np.linalg.lstsq(X, np.ones(len(full)), rcond=None)
    pred = X @ w
    print(f"{label}: {len(full)} full lines; residual sd of the fitted line width {np.std(pred - 1):.4f} (equal widths would give {np.std(X[:, :N].sum(1) / X[:, :N].sum(1).mean() - 1):.4f})")
    order = np.argsort(-w[:N])
    print("   widths (in rune units, mean 1): " + "  ".join(f"{lp.LAT[i]} {w[i] / w[:N].mean():.2f}" for i in order) + f"   separator {w[N] / w[:N].mean():.2f}")
    # first rune of the next line against the fitted width
    firsts = np.array([L[i + 1][0][0] for i in full]); allr = np.concatenate([L[i][0] for i in full])
    h = np.bincount(firsts, minlength=N); e = len(firsts) * np.bincount(allr, minlength=N) / len(allr)
    ratio = (h - e) / np.sqrt(np.maximum(e, 1e-9))
    ok = e > 3
    r = np.corrcoef(w[:N][ok], ratio[ok])[0, 1]
    print(f"   correlation between fitted width and surplus at the line start: r = {r:+.2f} (n = {ok.sum()} runes)")
    lasts = np.array([L[i][0][-1] for i in full]); h2 = np.bincount(lasts, minlength=N)
    ratio2 = (h2 - e) / np.sqrt(np.maximum(e, 1e-9))
    print(f"   correlation between fitted width and surplus at the line end:   r = {np.corrcoef(w[:N][ok], ratio2[ok])[0, 1]:+.2f}")
    if label.startswith("unsolved"): W_UNS = w.copy()
    else: print(f"   correlation of the widths fitted on unsolved and solved pages: r = {np.corrcoef(W_UNS[:N], w[:N])[0, 1]:+.2f}")
