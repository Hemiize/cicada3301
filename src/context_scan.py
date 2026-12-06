"""Tableau-free scan for a key symbol taken from the preceding ciphertext.
If the alphabet used for a rune is chosen by a symbol k (0..28) that can be computed from the
ciphertext before it, the contingency table 'k x rune' is far from flat for ANY tableau
(added, multiplied, mixed alphabets ...).  Contexts tried: the rune m places back (m 1..60),
runes of the previous 1-3 words (by place from start / end, also place mod 5 matched to the
place of the rune), sums of the previous word(s) (rune indices, primes, mod 29), running sums
of everything before in the section / in the clause / in the word, word and place counters
mod 29, and the same with the rune's own place mod 5 as part of the context (5 tables).
z: chi-square against its mean and spread for the same context with the runes shuffled inside
the section (30 shuffles).  Control: English, tableau = 29 random alphabets, key symbol = sum
of the previous cipher word mod 29, 10 % nulls."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
from words2 import word_spans2, text_words, rune_spell
N = 29
rng = np.random.default_rng(12)
PR = np.array(lp.PRIME)


def contexts(c, spans, clause_start):
    """c: runes of one section, spans: words, clause_start: bool per word. Returns dict name -> (context array, -1 = none)."""
    n = len(c); out = {}
    wid = np.zeros(n, dtype=np.int64); place = np.zeros(n, dtype=np.int64); wlen = np.zeros(n, dtype=np.int64); rplace = np.zeros(n, dtype=np.int64)
    for w, (a, b) in enumerate(spans):
        wid[a:b] = w; place[a:b] = np.arange(b - a); wlen[a:b] = b - a; rplace[a:b] = np.arange(b - a)[::-1]
    for m in range(1, 61):
        x = -np.ones(n, dtype=np.int64); x[m:] = c[:-m]; out[f"rune {m} back"] = x
    nw = len(spans)
    starts = np.array([a for a, b in spans]); ends = np.array([b for a, b in spans])
    cs = np.concatenate([[0], np.cumsum(c)]); cp = np.concatenate([[0], np.cumsum(PR[c])])
    wsum = cs[ends] - cs[starts]; wps = cp[ends] - cp[starts]
    for d in (1, 2, 3):
        pw = wid - d; ok = pw >= 0; pwc = np.where(ok, pw, 0)
        for x in range(6):
            src = starts[pwc] + x; good = ok & (src < ends[pwc]); v = -np.ones(n, dtype=np.int64); v[good] = c[src[good]]
            out[f"word -{d}, place {x} from start"] = v
            src = ends[pwc] - 1 - x; good = ok & (src >= starts[pwc]); v = -np.ones(n, dtype=np.int64); v[good] = c[src[good]]
            out[f"word -{d}, place {x} from end"] = v
        L = ends[pwc] - starts[pwc]
        for per in (3, 4, 5, 6, 7):
            src = starts[pwc] + (place % per) % np.maximum(L, 1); v = np.where(ok, c[np.minimum(src, n - 1)], -1); out[f"word -{d}, rune at (place mod {per}) mod its length"] = v
        src = starts[pwc] + place % np.maximum(L, 1); out[f"word -{d} repeated as key"] = np.where(ok, c[np.minimum(src, n - 1)], -1)
        src = ends[pwc] - 1 - place % np.maximum(L, 1); out[f"word -{d} reversed, repeated as key"] = np.where(ok, c[np.maximum(src, 0)], -1)
        out[f"sum of word -{d} mod 29"] = np.where(ok, wsum[pwc] % N, -1)
        out[f"prime sum of word -{d} mod 29"] = np.where(ok, wps[pwc] % N, -1)
        out[f"length of word -{d}"] = np.where(ok, np.minimum(L, 28), -1)
        for q in range(5):
            out[f"sum of word -{d} + place mod 29"] = np.where(ok, (wsum[pwc] + place) % N, -1)
            out[f"prime sum of word -{d} + place mod 29"] = np.where(ok, (wps[pwc] + place) % N, -1)
    idx = np.arange(n)
    out["sum of all runes before mod 29"] = np.where(idx > 0, cs[idx] % N, -1)
    out["prime sum of all runes before mod 29"] = np.where(idx > 0, cp[idx] % N, -1)
    out["sum of all runes before the word mod 29"] = cs[starts[wid]] % N
    out["prime sum of all runes before the word mod 29"] = cp[starts[wid]] % N
    out["sum of the runes before in the word mod 29"] = np.where(place > 0, (cs[idx] - cs[starts[wid]]) % N, -1)
    out["prime sum of the runes before in the word mod 29"] = np.where(place > 0, (cp[idx] - cp[starts[wid]]) % N, -1)
    cl = np.maximum.accumulate(np.where(clause_start, np.arange(nw), 0)); clst = starts[cl]            # start rune of the clause of each word
    out["sum of the runes before in the clause mod 29"] = np.where(idx > clst[wid], (cs[idx] - cs[clst[wid]]) % N, -1)
    out["prime sum of the runes before in the clause mod 29"] = np.where(idx > clst[wid], (cp[idx] - cp[clst[wid]]) % N, -1)
    out["word number mod 29"] = wid % N; out["rune number mod 29"] = idx % N
    out["word number in the clause mod 29"] = (wid - cl[wid]) % N
    out["place x word length"] = np.where((place < 5) & (wlen < 6), place * 5 + wlen - 1, -1)
    out["sum of the two runes before mod 29"] = np.where(idx > 1, (np.roll(c, 1) + np.roll(c, 2)) % N, -1)
    out["difference of the two runes before mod 29"] = np.where(idx > 1, (np.roll(c, 1) - np.roll(c, 2)) % N, -1)
    return out, place


def chi(tab):
    r = tab.sum(1, keepdims=True); col = tab.sum(0, keepdims=True); e = r * col / max(tab.sum(), 1)
    ok = e > 0
    return float((((tab - e) ** 2)[ok] / e[ok]).sum())


def tables(secs, shuffle=False):
    """secs: list of (c, spans, clause_start). Returns dict name -> chi-square (5 place classes summed for the '| place mod 5' variant)."""
    acc = {}
    for c, spans, cst in secs:
        ctx, place = contexts(c, spans, cst)
        cc = c[rng.permutation(len(c))] if shuffle else c
        for name, k in ctx.items():
            ok = k >= 0
            t = acc.setdefault(name, np.zeros((N, N))); np.add.at(t, (k[ok], cc[ok]), 1)
            t5 = acc.setdefault(name + " | place mod 5", np.zeros((5, N, N))); np.add.at(t5, (place[ok] % 5, k[ok], cc[ok]), 1)
    return {name: (chi(t) if t.ndim == 2 else sum(chi(x) for x in t)) for name, t in acc.items()}


def run(secs, label, nsh=30):
    real = tables(secs)
    sh = {}
    for _ in range(nsh):
        for name, v in tables(secs, shuffle=True).items():
            sh.setdefault(name, []).append(v)
    rows = sorted(((real[n] - np.mean(sh[n])) / np.std(sh[n]), n, real[n], np.mean(sh[n])) for n in real)[::-1]
    zz = np.array([r[0] for r in rows])
    print(f"{label}: {len(rows)} contexts; z mean {zz.mean():+.2f}, sd {zz.std():.2f}; largest:")
    for z, n, v, m in rows[:10]:
        print(f"   z {z:+6.1f}  {n}  (chi-square {v:.0f}, shuffled {m:.0f})")
    sys.stdout.flush()
    return rows


def load_real():
    secs = []
    for k in range(7, 16):
        text = S[k]; c = np.array(lp.idx(text)); spans = word_spans2(text)
        # clause starts: a word is the first of a clause if a '.' lies between it and the word before
        pos = 0; marks = []; dot = True; cur = False
        for ch in text:
            if ch in lp.RUNE_IDX:
                if not cur:
                    marks.append(dot); dot = False; cur = True
                pos += 1
            elif ch in "/%" or ch == chr(10):
                continue
            else:
                cur = False
                if ch == ".":
                    dot = True
        secs.append((c, spans, np.array(marks[:len(spans)])))
    return secs


if __name__ == "__main__":
    # control
    EW = [np.array(rune_spell(w)) for w in text_words(os.path.join(os.path.dirname(__file__), "..", "data", "texts", "emerson_essays1.txt"))]
    EW = [w for w in EW if len(w)][10000:12900]
    TAB = np.array([rng.permutation(N) for _ in range(N)])
    out = []; spans = []; prev = 0
    for w in EW:
        w2 = []
        for x in w:
            while rng.random() < 0.10:
                w2.append(-1)
            w2.append(x)
        w = np.array(w2); cw = np.where(w < 0, rng.integers(0, N, len(w)), TAB[prev, np.where(w < 0, 0, w)])
        spans.append((len(out), len(out) + len(cw))); out += cw.tolist(); prev = int(cw.sum()) % N
    cst = np.zeros(len(spans), dtype=bool); cst[::9] = True
    run([(np.array(out), spans, cst)], "control (English, 29 random alphabets, key = sum of the previous cipher word, 10 % nulls)", nsh=10)
    run(load_real(), "real text, sections 7-15")
