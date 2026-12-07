"""Detail of 'rune counts depend on the place in the printed line' (layout_key_test.py, z +3.6):
chi-square per column (28 degrees), the columns counted from the left and from the right, per
section, and the runes that stand out.  Also the same for the read pages' cipher text."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from solved import S
N = 29


def lines_of(k):
    out = []; cur = []
    for ch in S[k]:
        if ch in lp.RUNE_IDX:
            cur.append(lp.RUNE_IDX[ch])
        elif ch in "/%&$" and cur:
            if ch == "/":
                out.append(cur); cur = []
    if cur:
        out.append(cur)
    return out


def table(secs, maxc=26):
    t = np.zeros((maxc, N)); sec_t = {}
    for k in secs:
        st = np.zeros((maxc, N))
        for ln in lines_of(k):
            for j, r in enumerate(ln[:maxc]):
                st[j, r] += 1
        sec_t[k] = st; t += st
    return t, sec_t


def chis(t, col):
    row = t.sum(1); ex = row[:, None] * col[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(ex > 0, (t - ex) ** 2 / ex, 0).sum(1), row


UN = list(range(7, 16))
t, sec_t = table(UN); col = t.sum(0) / t.sum()
x, row = chis(t, col)
print("unread pages, chi-square of the rune counts per column of the printed line (28 degrees of freedom; 5 % limit 41.3, 0.1 % limit 56.9)")
print("  column:   " + " ".join(f"{j:4d}" for j in range(len(x))))
print("  runes:    " + " ".join(f"{int(v):4d}" for v in row))
print("  chi-sq:   " + " ".join(f"{v:4.0f}" for v in x))
for j in np.argsort(-x)[:4]:
    e = row[j] * col; dev = (t[j] - e) / np.sqrt(e)
    print(f"  column {j}: " + ", ".join(f"{lp.LAT[i]} {int(t[j, i])} (expected {e[i]:.1f})" for i in np.argsort(-np.abs(dev))[:5]))
print("per section, chi-square summed over columns 0-21 (616 degrees):")
for k in UN:
    st = sec_t[k]
    if st.sum() < 500:
        continue
    c2 = st.sum(0) / st.sum(); xs, rs = chis(st[:22], c2); df = 22 * 28
    print(f"   section {k:2d}: {xs.sum():6.0f}  z {(xs.sum() - df) / np.sqrt(2 * df):+.2f}   largest column {int(np.argmax(xs))} ({xs.max():.0f})")
ts, _ = table([0, 1, 2, 3, 4, 5, 6, 16, 17]); cs = ts.sum(0) / ts.sum(); xs, rs = chis(ts[:22], cs)
print(f"read pages (cipher runes): sum over columns 0-21 {xs.sum():.0f} on 616, z {(xs.sum() - 616) / np.sqrt(1232):+.2f}")
# doubles by column: does the missing-doubles rule know the line?
