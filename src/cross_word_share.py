"""Do runes in DIFFERENT words share an alphabet?  The five-apart echo says: inside a word, place j and
place j + 5 share one.  If the alphabets come from a key that moves on by a fixed or length-dependent amount
per word (word w takes K[n_w + (j mod 5)]), then some places of neighbouring words share a key value and
echo at the English rate (about 6.5 %) instead of 1/29.
  1. word distance dw = 1..6, places (j mod 5, j' mod 5): pooled echo rate (25 cells per dw)
  2. dw = 1, by the length of the first word (1..8) and (j mod 5, j' mod 5)
  3. dw = 1, by the lengths of both words (capped at 6) and (j, j') uncapped below 6
  4. alphabets set by the layout alone: IoC inside classes (L, j), (L, places from the end), (L of the word
     before, j), (L of the next word, j), (word number in sentence, j mod 5), (words to the end of the sentence, j mod 5)
Null: the same with the runes shuffled inside each word (keeps layout and in-word content)."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import word5_key as W5
N = 29


def cells(c, wb, j, L, rng=None):
    """returns dict name -> (k, n)"""
    words = {}
    for i in range(len(c)):
        words.setdefault(int(wb[i]), []).append(int(c[i]))
    W = [words[w] for w in sorted(words)]
    if rng is not None:
        W = [list(rng.permutation(w)) for w in W]
    out = {}
    def add(name, eq):
        k, n = out.get(name, (0, 0)); out[name] = (k + int(eq), n + 1)
    for w in range(len(W)):
        a = W[w]
        for dw in range(1, 7):
            if w + dw >= len(W):
                break
            b = W[w + dw]
            for x in range(len(a)):
                for y in range(len(b)):
                    eq = a[x] == b[y]
                    add(("1", dw, x % 5, y % 5), eq)
                    if dw == 1:
                        add(("2", min(len(a), 8), x % 5, y % 5), eq)
                        if x < 6 and y < 6:
                            add(("3", min(len(a), 6), min(len(b), 6), x, y), eq)
    return out


def zs(out, minn=150):
    res = []
    for name, (k, n) in out.items():
        if n >= minn:
            res.append(((k - n / N) / np.sqrt(n / N * (1 - 1 / N)), name, k, n))
    return res


def class_ioc(cls, c):
    cls = np.unique(cls, return_inverse=True)[1]; nc = cls.max() + 1
    t = np.bincount(cls * N + c, minlength=nc * N).reshape(nc, N).astype(float); n = t.sum(1)
    co = (t * (t - 1)).sum(); pr = (n * (n - 1)).sum()
    return co / pr * N, (co / pr * N - 1) / np.sqrt(2 * (N - 1) / pr)


if __name__ == "__main__":
    rng = np.random.default_rng(5)
    Ly = W5.layout(); c = Ly["c"]; wb = Ly["wb"]; j = Ly["j"]
    L = np.bincount(wb)[wb]
    real = zs(cells(c, wb, j, L))
    for part in ("1", "2", "3"):
        r = sorted([x for x in real if x[1][0] == part], reverse=True); z = np.array([x[0] for x in r])
        print(f"part {part}: {len(r)} cells, mean z {z.mean():+.2f}, sd {z.std():.2f}; largest: " + "; ".join(f"{nm[1:]}: {k}/{n} (z {a:+.1f})" for a, nm, k, n in r[:5]))
    mx = {"1": [], "2": [], "3": []}
    for t in range(12):
        nul = zs(cells(c, wb, j, L, rng))
        for part in mx:
            mx[part].append(max(x[0] for x in nul if x[1][0] == part))
    for part in mx:
        print(f"   null part {part} (runes shuffled inside words, 12 texts): largest z {np.mean(mx[part]):.1f} on average, up to {np.max(mx[part]):.1f}")
    # planted: key slides by one per word, five alphabets per word from a random key stream, English plaintext
    from fingerprint import prose_corpus
    eng = np.array(prose_corpus("runes", "train")[:len(c)], dtype=np.int64)
    K = rng.integers(0, N, 40000); T = np.array([rng.permutation(N) for _ in range(N)])
    for nm, idx in (("slides by 1 per word", wb + j % 5), ("slides by 2 per word", 2 * wb + j % 5), ("slides by the word length capped at 4", None)):
        if idx is None:
            starts = np.zeros(int(wb.max()) + 2, dtype=np.int64); Lw = np.bincount(wb)
            starts[1:len(Lw) + 1] = np.cumsum(np.minimum(Lw, 4)); idx = starts[wb] + j % 5
        cc = T[K[idx], eng]; r = sorted(zs(cells(cc, wb, j, L)), reverse=True)
        print(f"   planted ({nm}, any tableau): largest " + "; ".join(f"{n2}: {k}/{n} (z {a:+.1f})" for a, n2, k, n in r[:3]))
    print("4. alphabets set by the layout alone (IoC x 29 inside classes, z)")
    sec = Ly["sec"]; wc = Ly["wc"]; ws = Ly["ws"]
    Lw = np.bincount(wb); Lprev = np.concatenate([[0], Lw[:-1]])[wb]; Lnext = np.concatenate([Lw[1:], [0]])[wb]
    # words to the end of the sentence
    key = sec * 100000 + (ws - wc)            # sentence id: section and word number of the sentence start
    sid = np.unique(key, return_inverse=True)[1]; last = np.zeros(sid.max() + 1, dtype=np.int64); np.maximum.at(last, sid, wc); toend = last[sid] - wc
    for nm, cls in (("word length, place", L * 100 + j), ("word length, places from the end", L * 100 + (L - 1 - j)), ("length of the word before, place", Lprev * 100 + j), ("length of the next word, place", Lnext * 100 + j),
                    ("length of the word before, word length, place mod 5", (Lprev * 100 + L) * 10 + j % 5), ("word number in the sentence, place mod 5", np.minimum(wc, 40) * 10 + j % 5), ("words to the end of the sentence, place mod 5", np.minimum(toend, 40) * 10 + j % 5),
                    ("word number in the sentence, place", np.minimum(wc, 40) * 100 + j), ("word number in the section mod 5, place mod 5", (ws % 5) * 10 + j % 5), ("section, word length, place", (sec * 100 + L) * 100 + j)):
        k, z = class_ioc(cls, c); print(f"   {nm}: {k:.4f} (z {z:+.1f})")
