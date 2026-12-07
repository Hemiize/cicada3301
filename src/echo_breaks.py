"""The five-apart echo inside words, looked at across word breaks.
If the echo comes from a short repeating alphabet cycle that does not stop at a word break but JUMPS
there (a space that uses up or skips key letters), then rune pairs with exactly one break between them
show the echo at another distance (5 - jump, 10 - jump ...), and the phase
    phase(i) = (i + jump x breaks before i) mod period
splits the text into classes that are each one alphabet.
  1. echo rate by distance 1..16 and number of word breaks between (0, 1, 2, 3)
  2. echo rate across one break as a function of (place of the first rune counted from the END of its
     word, place of the second rune counted from the START of its word)  -> a key that restarts at the
     word start shows as a diagonal here
  3. phase classes: IoC inside the classes for period 2..40, jump 0..period-1, the count of breaks
     restarting at each section / each sentence (clause mark) / never
English control for 1."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from solved import S
from words2 import word_spans2
N = 29


def load():
    out = []
    for k in range(7, 16):
        r = np.array(lp.idx(S[k]), dtype=np.int64); sp = word_spans2(S[k])
        wid = np.zeros(len(r), dtype=np.int64); st = np.zeros(len(r), dtype=np.int64); en = np.zeros(len(r), dtype=np.int64)
        for w, (a, b) in enumerate(sp):
            wid[a:b] = w; st[a:b] = np.arange(b - a); en[a:b] = np.arange(b - a)[::-1]
        out.append((k, r, wid, st, en))
    return out


def z(k, n, p=1 / N):
    return (k - n * p) / np.sqrt(n * p * (1 - p)) if n else 0.0


if __name__ == "__main__":
    D = load()
    print("1. equal runes at distance d, by number of word breaks between (rate %, z against 1/29; slots)")
    for nb in range(4):
        cells = []
        for d in range(1, 17):
            k = n = 0
            for _, r, wid, st, en in D:
                m = (wid[d:] - wid[:-d]) == nb
                n += int(m.sum()); k += int((r[d:][m] == r[:-d][m]).sum())
            cells.append(f"d{d}: {100 * k / max(n, 1):.2f} ({z(k, n):+.1f}; {n})")
        print(f"   {nb} breaks: " + "  ".join(cells))
    print("2. exactly one break between: first rune e places before the end of its word, second rune s places after the start of its word (z; only cells with 150 or more slots)")
    rows = []
    for e in range(0, 8):
        for s in range(0, 8):
            k = n = 0; d = e + s + 1
            for _, r, wid, st, en in D:
                m = ((wid[d:] - wid[:-d]) == 1) & (en[:-d] == e) & (st[d:] == s)
                n += int(m.sum()); k += int((r[d:][m] == r[:-d][m]).sum())
            if n >= 150:
                rows.append((z(k, n), e, s, k, n))
    zs = np.array([a[0] for a in rows]); rows.sort(reverse=True)
    print(f"   {len(rows)} cells, mean z {zs.mean():+.2f}, sd {zs.std():.2f}; largest: " + "; ".join(f"end-{e} / start+{s}: {k} of {n} (z {a:+.1f})" for a, e, s, k, n in rows[:5]))
    # same place counted from the word start in neighbouring words (key restarts at every word and is the same for both)
    print("   same place from the word start in the next word (a key that restarts at each word and stays the same):")
    cells = []
    for s in range(0, 8):
        k = n = 0
        for _, r, wid, st, en in D:
            first = np.flatnonzero(st == 0)
            for a, b in zip(first[:-1], first[1:]):
                if a + s < b and b + s < len(r) and wid[b + s] == wid[b]:
                    n += 1; k += int(r[a + s] == r[b + s])
        cells.append(f"place {s}: {k} of {n} (z {z(k, n):+.1f})")
    print("   " + "  ".join(cells))
    print("3. phase classes (IoC x 29 inside the classes; flat = 1, one alphabet per class = about 1.7)")
    for restart in ("section", "never"):
        res = []
        off = 0; I = []; W = []; R = []
        for _, r, wid, st, en in D:
            I.append(np.arange(len(r)) + (off if restart == "never" else 0)); W.append(wid + (off if restart == "never" else 0)); R.append(r)
            if restart == "never":
                off += len(r) + 0
        I = np.concatenate(I); W = np.concatenate(W); R = np.concatenate(R)
        if restart == "never":                      # running counts over the whole text
            I = np.arange(len(R)); wc = 0; W2 = []
            for _, r, wid, st, en in D:
                W2.append(wid + wc); wc += int(wid.max()) + 1
            W = np.concatenate(W2)
        for P in range(2, 41):
            for j in range(P):
                ph = (I + j * W) % P
                t = np.bincount(ph * N + R, minlength=P * N).reshape(P, N).astype(float); n = t.sum(1)
                co = (t * (t - 1)).sum(); pr = (n * (n - 1)).sum(); k = co / pr * N
                res.append(((k - 1) / np.sqrt(2 * (N - 1) / pr), P, j, k))
        zz = np.array([a[0] for a in res]); res.sort(reverse=True)
        print(f"   breaks counted from: {restart}: {len(res)} tests, mean z {zz.mean():+.2f}, sd {zz.std():.2f}; largest: " + "; ".join(f"period {P} jump {j}: {k:.4f} (z {a:+.1f})" for a, P, j, k in res[:4]))
