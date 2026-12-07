"""Follow-up to stop_profile.py: why do the words next to the full stops of sections 7-15 show no
English profile (long word before the stop, short word after it)?
1. Mixtures of reading directions.  If some units are written backwards (alternate lines =
   boustrophedon, alternate pages, alternate clauses, some sections), each stop has the pair
   (long, short) or (short, long).  Split the stops by the parity of the line (in the page and in
   the section), of the page, of the clause number, and print word-before / word-after per class.
   Also the correlation between the two lengths over the stops (a mixture makes it negative:
   about -0.2 for English).
2. Correlation of neighbouring word lengths at lags 1-5 inside clauses, unsolved / solved / Emerson
   (English: a long word is followed by a short one).
3. The same profile around line ends and page ends (if the text were set line by line, or the key
   restarted there, something might show)."""
import sys, os, re
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from solved import S
from words2 import word_spans2, rune_spell, plain_spell
rng = np.random.default_rng(11)


def stops_of(secs):
    """per stop: (before, after, line in page, line in section, page in section, clause number, section, share of the line before the stop)"""
    rows = []; allw = []
    for k in secs:
        t = S[k]; spans = word_spans2(t); ends = {b: i for i, (a, b) in enumerate(spans)}
        r = 0; lp_ = ls = pg = cl = 0
        for ch in t:
            if ch in lp.RUNE_IDX:
                r += 1
            elif ch == "/":
                lp_ += 1; ls += 1
            elif ch == "%":
                pg += 1; lp_ = 0
            elif ch == "." and r in ends:
                i = ends[r]
                if i + 1 < len(spans):
                    rows.append((spans[i][1] - spans[i][0], spans[i + 1][1] - spans[i + 1][0], lp_, ls, pg, cl, k))
                cl += 1
        allw += [b - a for a, b in spans]
    return np.array(rows), np.array(allw)


def show(name, rows, allw):
    mu = allw.mean(); sd = allw.std(); n = len(rows)
    if n == 0:
        return
    b = rows[:, 0]; a = rows[:, 1]; d = b - a; se = sd * np.sqrt(2 / n)
    print(f"   {name:34s} {n:4d} stops: before {b.mean():.2f}  after {a.mean():.2f}  difference {d.mean():+.2f} (z {d.mean() / se:+.1f})")


def autocorr(clauses, lags=5):
    out = []
    allw = np.array([x for c in clauses for x in c], dtype=float); mu = allw.mean(); var = allw.var()
    for L in range(1, lags + 1):
        x = np.array([c[i] for c in clauses for i in range(len(c) - L)], dtype=float); y = np.array([c[i + L] for c in clauses for i in range(len(c) - L)], dtype=float)
        out.append((float(((x - mu) * (y - mu)).mean() / var), 1 / np.sqrt(len(x))))
    return out


def clauses_lp(secs):
    out = []
    for k in secs:
        t = S[k]; spans = word_spans2(t); r = 0; ends = set()
        for ch in t:
            if ch in lp.RUNE_IDX:
                r += 1
            elif ch == ".":
                ends.add(r)
        cur = []
        for a, b in spans:
            cur.append(b - a)
            if b in ends:
                out.append(cur); cur = []
        if cur:
            out.append(cur)
    return out


def clauses_text(path, spell):
    with open(path, encoding="utf-8", errors="replace") as f:
        raw = f.read()
    out = []
    for sent in re.split(r"[.!?]+", raw):
        ws = []
        for w in re.findall(r"[A-Za-z]+", sent):
            try:
                ws.append(len(spell(w.upper())))
            except Exception:
                pass
        if ws:
            out.append(ws)
    return out


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    un, wu = stops_of(range(7, 16)); so, ws = stops_of([0, 1, 2, 3, 4, 5, 6, 16, 17])
    print("1. stops split by classes (difference = word before minus word after; English: about +1.6 to +2.4)")
    show("solved pages, all", so, ws)
    show("unsolved, all", un, wu)
    for nm, col in (("line in page", 2), ("line in section", 3), ("page in section", 4), ("clause number", 5)):
        for par in (0, 1):
            show(f"unsolved, {nm} {'even' if par == 0 else 'odd'}", un[un[:, col] % 2 == par], wu)
    for m in (3, 4):
        for res in range(m):
            show(f"unsolved, line in page mod {m} = {res}", un[un[:, 2] % m == res], wu)
    for nm, rows in (("solved pages", so), ("unsolved", un)):
        b = rows[:, 0].astype(float); a = rows[:, 1].astype(float); r = np.corrcoef(b, a)[0, 1]
        sh = [np.corrcoef(rng.permutation(b), a)[0, 1] for _ in range(2000)]
        both = ((b <= 2) & (a <= 2)).mean(); one = ((b <= 2) ^ (a <= 2)).mean()
        print(f"   {nm}: correlation of the two lengths over the stops {r:+.3f} (shuffled sd {np.std(sh):.3f}); exactly one of the two has at most 2 runes: {one:.3f}, both: {both:.3f}")
    em = os.path.join(here, "..", "data", "texts", "emerson_essays1.txt"); ec = clauses_text(em, plain_spell)
    b = np.array([c[-1] for c in ec[:-1]], float); a = np.array([c[0] for c in ec[1:]], float)
    flip = rng.random(len(b)) < 0.5; bb = np.where(flip, a, b); aa = np.where(flip, b, a)
    print(f"   Emerson (letter spelling), natural: correlation {np.corrcoef(b, a)[0, 1]:+.3f}; exactly one short {((b <= 2) ^ (a <= 2)).mean():.3f}, both {((b <= 2) & (a <= 2)).mean():.3f}")
    print(f"   Emerson with half of the stops mirrored (mixture of directions): correlation {np.corrcoef(bb, aa)[0, 1]:+.3f}; before {bb.mean():.2f}, after {aa.mean():.2f}; exactly one short {((bb <= 2) ^ (aa <= 2)).mean():.3f}")
    print("2. correlation of word lengths inside clauses at lags 1-5 (+- one standard error)")
    for nm, c in (("unsolved", clauses_lp(range(7, 16))), ("solved pages", clauses_lp([0, 1, 2, 3, 4, 5, 6, 16, 17])), ("Emerson, rune spelling", clauses_text(em, rune_spell)), ("Emerson, letter spelling", ec)):
        print(f"   {nm:26s} " + "  ".join(f"{r:+.3f} +-{e:.3f}" for r, e in autocorr(c)))
    # Emerson cut into samples of the unsolved size: spread of the lag-1 correlation and of the stop difference
    flat = [c for c in ec]; res = []; dif = []
    i = 0
    while i + 170 <= len(flat) and len(res) < 20:
        part = flat[i:i + 168]; i += 168
        res.append(autocorr(part, 1)[0][0]); dif.append(np.mean([part[j][-1] - part[j + 1][0] for j in range(167)]))
    print(f"   Emerson in {len(res)} samples of 168 sentences: lag-1 correlation {np.mean(res):+.3f} (sd {np.std(res):.3f}, range {min(res):+.3f} to {max(res):+.3f}); before minus after {np.mean(dif):+.2f} (sd {np.std(dif):.2f}, smallest {min(dif):+.2f})")
