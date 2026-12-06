"""Do the alphabets of a word come from neighbouring text?  Any tableau: table (context rune x rune).
 (a) cipher rune m places after the word end, per place class (place mod 5)
 (b) the rune in the same column of the line above / below (and columns +-1, +-2), all runes and per place class
 (c) the word with the same number in the previous / next line or clause: its rune at place (j mod 5)
 (d) the previous / next word of the same line: its rune at place (j mod 5), counted from start and from end"""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
N = 29
res = []
X = {}   # context name -> ([ctx], [rune])
def add(name, ctx, r):
    a = X.setdefault(name, ([], [])); a[0].append(ctx); a[1].append(r)
for k in range(7, 16):
    text = S[k]
    runes = []      # (rune, line, col, word, place, clause)
    line = col = word = clause = 0; place = 0; inword = False
    for ch in text:
        if ch in lp.RUNE_IDX:
            if not inword: inword = True; place = 0
            runes.append([lp.RUNE_IDX[ch], line, col, word, place, clause]); col += 1; place += 1
        elif ch == chr(10):
            line += 1; col = 0
        elif ch in "/%":
            continue
        else:
            if inword: word += 1; inword = False
            if ch == ".": clause += 1
    R = np.array(runes); n = len(R)
    if n < 50: continue
    c = R[:, 0]
    wstart = {}; wend = {}
    for i, r in enumerate(R):
        wstart.setdefault(r[3], i); wend[r[3]] = i
    grid = {(r[1], r[2]): r[0] for r in R}
    # words per line (by the line of their first rune) and per clause
    wl = {}; wc = {}
    for w in sorted(wstart):
        wl.setdefault(R[wstart[w], 1], []).append(w); wc.setdefault(R[wstart[w], 5], []).append(w)
    wline = {w: (l, i) for l, ws in wl.items() for i, w in enumerate(ws)}
    wcl = {w: (l, i) for l, ws in wc.items() for i, w in enumerate(ws)}
    def wr(w, j, end=False):
        if w not in wstart: return None
        L = wend[w] - wstart[w] + 1
        if j >= L: return None
        return c[wend[w] - j] if end else c[wstart[w] + j]
    for i, r in enumerate(R):
        ru, ln, co, w, pl, cla = r; pc = pl % 5
        for m in range(1, 13):
            if wend[w] + m < n: add(f"rune {m} after the word, place class {pc}", c[wend[w] + m], ru)
        for dl in (-1, 1, -2, 2):
            for dc in (0, -1, 1, -2, 2):
                v = grid.get((ln + dl, co + dc))
                if v is not None:
                    add(f"line {dl:+d}, column {dc:+d}", v, ru); add(f"line {dl:+d}, column {dc:+d}, place class {pc}", v, ru)
        l, iw = wline[w]
        for dl in (-1, 1, -2, 2):
            ws = wl.get(l + dl)
            if ws and iw < len(ws):
                v = wr(ws[iw], pc)
                if v is not None: add(f"word with the same number in line {dl:+d}", v, ru)
            if ws and iw < len(ws):
                v = wr(ws[len(ws) - 1 - iw], pc) if iw < len(ws) else None
                if v is not None: add(f"word with the same number from the end in line {dl:+d}", v, ru)
        l, iw = wcl[w]
        for dl in (-1, 1):
            ws = wc.get(l + dl)
            if ws and iw < len(ws):
                v = wr(ws[iw], pc)
                if v is not None: add(f"word with the same number in clause {dl:+d}", v, ru)
        for dw in (-1, 1, -2, 2, -3, 3):
            for end in (False, True):
                v = wr(w + dw, pc, end)
                if v is not None: add(f"word {dw:+d}, rune {pc} from the {'end' if end else 'start'}", v, ru)
def z(x, y):
    x = np.array(x); y = np.array(y); n = len(x)
    t = np.bincount(x * N + y, minlength=N * N).reshape(N, N).astype(float)
    e = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / n
    with np.errstate(divide="ignore", invalid="ignore"):
        chi = np.where(e > 0, (t - e) ** 2 / e, 0).sum()
    df = ((t.sum(1) > 0).sum() - 1) * ((t.sum(0) > 0).sum() - 1)
    return (chi - df) / np.sqrt(2 * df)
for name, (a, b) in X.items():
    if len(a) >= 400: res.append((z(a, b), name, len(a)))
zs = np.array([r[0] for r in res])
print(f"{len(res)} contexts: mean z {zs.mean():+.2f}, sd {zs.std():.2f}")
for r in sorted(res, reverse=True)[:12]:
    print(f"  z {r[0]:+.2f}  {r[1]}  ({r[2]} runes)")
