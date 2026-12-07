"""Do the runes of the odd-sum words (or the running text) give the key of the even-sum words?
Key streams: the runes of the odd-sum words in order; of the even-sum words; all runes.
Laws for rune j of an even-sum word (five alphabets per word, so the key index uses j mod 5):
  A  the stream is used in blocks of five by the even-sum words in order (block = rank of the word)
  B  as A, but a word takes only min(length, 5) key runes
  C  the five stream runes just before the word (stream position of the word start - 5 + j mod 5)
  D  the five stream runes from the word start on (position + j mod 5)
  E  as C, read backwards (the nearest rune first)
each with an offset of -40..+40 stream runes, counted over the whole text, per section and per clause.
Statistic: chi-square of the table key rune x cipher rune as z (any tableau shows).
Null: the same laws at offsets 300..1500 away.  Control: English under a random tableau with law C, odd stream.
Output: odd_stream_key.txt"""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK, agx_lib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Ly = CK.layout(); c0 = Ly["c"].astype(int); n = len(c0); w = Ly["w"]; sec = Ly["sec"]; cl = Ly["cl"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L)
pos = np.arange(n) - first[wi]; wsec = sec[first]; wcl = wsec * 100000 + cl[first]
N = 29


def zchi(k, x):
    T = np.zeros((N, N)); np.add.at(T, (k, x), 1)
    r = T.sum(1, keepdims=True); s = T.sum(0, keepdims=True); e = r * s / T.sum()
    m = e > 0
    chi = ((T - e)[m] ** 2 / e[m]).sum(); dof = ((r > 0).sum() - 1) * ((s > 0).sum() - 1)
    return (chi - dof) / np.sqrt(2 * dof)


def build(c):
    beta = (np.add.reduceat(c, first) % 2)
    ev_r = beta[wi] == 0                                   # runes of even-sum words
    streams = {"odd-sum runes": np.where(~ev_r)[0], "even-sum runes": np.where(ev_r)[0], "all runes": np.arange(n)}
    return beta, ev_r, streams


def laws(c, beta, ev_r, sidx, unit):
    """for every rune of an even-sum word: index into the stream (positions sidx of the text), per law, before the offset.
    unit: None (whole text), wsec or wcl: counters restart per unit and the stream is taken inside the unit"""
    in_stream = np.zeros(n, int); in_stream[sidx] = 1
    before = np.cumsum(in_stream) - in_stream              # stream runes before text position i
    ev_w = np.where(beta == 0)[0]
    out = {k: np.full(n, -10 ** 9) for k in "ABCDE"}
    u = np.zeros(nw, int) if unit is None else unit
    rank = np.zeros(nw, int); used = np.zeros(nw, int); ubase = np.zeros(nw, int)
    r = 0; us = 0; last = None
    for t in range(nw):
        if last is None or u[t] != last:
            r = 0; us = 0; last = u[t]; base = before[first[t]]
        ubase[t] = base; rank[t] = r; used[t] = us
        if beta[t] == 0:
            r += 1; us += min(L[t], 5)
    for t in ev_w:
        a = first[t]; l = L[t]; j = np.arange(l) % 5
        out["A"][a:a + l] = ubase[t] + 5 * rank[t] + j
        out["B"][a:a + l] = ubase[t] + used[t] + j
        out["C"][a:a + l] = before[a] - 5 + j
        out["D"][a:a + l] = before[a] + j
        out["E"][a:a + l] = before[a] - 1 - j
    return out


def scan(c, P, tag, offs=range(-40, 41), far=range(300, 1500, 7), show=6):
    beta, ev_r, streams = build(c); rows = []; nulls = []
    for sn, sidx in streams.items():
        S = c[sidx]; ns = len(S)
        for un, unit in (("whole text", None), ("per section", wsec), ("per clause", wcl)):
            LW = laws(c, beta, ev_r, sidx, unit)
            for ln_, idx in LW.items():
                if un != "whole text" and ln_ in "CDE":
                    continue                               # C, D, E do not depend on the unit
                sel = idx > -10 ** 8
                for off in list(offs) + list(far):
                    k = idx[sel] + off; ok = (k >= 0) & (k < ns)
                    if ok.sum() < 2000:
                        continue
                    kk = S[k[ok]]; xx = c[sel][ok]
                    # a rune must not be its own key
                    same = sidx[k[ok]] == np.where(sel)[0][ok]
                    z = zchi(kk[~same], xx[~same])
                    (rows if off in offs else nulls).append((z, sn, un, ln_, off, int((~same).sum())))
    z = np.array([r[0] for r in rows]); zn = np.array([r[0] for r in nulls])
    rows.sort(key=lambda r: -r[0])
    P(f"\n== {tag}: {len(rows)} tests; z mean {z.mean():+.2f}, sd {z.std():.2f}, largest {z.max():+.1f}; far offsets ({len(zn)}): mean {zn.mean():+.2f}, sd {zn.std():.2f}, largest {zn.max():+.1f}")
    for r in rows[:show]:
        P(f"   z {r[0]:+6.1f}  {r[1]}, {r[2]}, law {r[3]}, offset {r[4]:+d} ({r[5]} runes)")
    return rows


if __name__ == "__main__":
    out = open(os.path.join(ROOT, "odd_stream_key.txt"), "w", encoding="utf-8")

    def P(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); out.write(s + "\n"); out.flush()

    scan(c0, P, "the text")
    # control
    rng = np.random.default_rng(8); tok = agx_lib.english_tokens(); by = {}
    for t in tok:
        by.setdefault(len(t), []).append(t)
    beta0 = np.add.reduceat(c0, first) % 2
    for law, sname in (("C", "odd-sum runes"), ("A", "odd-sum runes"), ("E", "all runes")):
        x = rng.integers(0, N, n)
        # odd-flag words: random runes with odd sum; even-flag words: English under T[key][plain], sum forced even by redrawing
        T = np.array([rng.permutation(N) for _ in range(N)])
        for t in range(nw):                                 # first pass: noise with the right parity everywhere
            a = first[t]; l = L[t]
            while x[a:a + l].sum() % 2 != beta0[t]:
                x[a:a + l] = rng.integers(0, N, l)
        ok_words = 0
        for t in range(nw):
            if beta0[t]:
                continue
            a = first[t]; l = L[t]; j = np.arange(l) % 5
            ev_r = beta0[wi] == 0
            sidx = np.where(~ev_r)[0] if sname.startswith("odd") else np.arange(n)
            before = int((sidx < a).sum())
            if law == "C":
                k = before - 5 + j
            elif law == "A":
                k = 5 * int((beta0[:t] == 0).sum()) + j
            else:
                k = before - 1 - j
            if k.min() < 0 or k.max() >= len(sidx):
                continue
            cand = by.get(int(l)) or by[max(q for q in by if q <= l)]
            for _ in range(60):                             # the plaintext word is redrawn until the sum is even
                p = np.resize(cand[rng.integers(len(cand))], l); y = T[x[sidx[k]], p]
                if y.sum() % 2 == 0:
                    x[a:a + l] = y; ok_words += 1; break
        P(f"\ncontrol: English under a random tableau, law {law}, stream '{sname}', offset 0 ({ok_words} even-sum words keyed)")
        scan(x, P, f"control law {law}", show=3)
