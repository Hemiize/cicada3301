"""Audit 1: does any stretch of sections 7-15 (section / page / line, forwards and reversed)
decrypt with one of the solved recipes?  Controls: the solved sections, and the same engine on a
shuffled copy of each unit (chance baseline).  Output: audit_recipes.txt"""
import sys, os, random
sys.path.insert(0, os.path.dirname(__file__))
import lp, bigdict
ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = open(os.path.join(ROOT, "audit_recipes.txt"), "w", encoding="utf-8")
DICT = bigdict.DICT
NGW = {w for w in DICT}
RI = lp.RUNE_IDX
PR = lp.primes(20000)
TOT = [p - 1 for p in PR]
KD = lp.word_key("DIUINITY")
KC = lp.word_key("FIRFUMFERENFE")


def P(*a):
    print(*a, file=OUT, flush=True)


raw = lp.load_raw()
secs = raw.split("$")


def units(k):
    """Yield (label, runes, spans, global_offset_in_section) for section, each page, each line."""
    s = secs[k]
    out = []
    # rune stream with page/line ids and word ids
    runes, page, line, wid = [], [], [], []
    pg = ln = w = 0
    inword = False
    for ch in s:
        if ch in RI:
            runes.append(RI[ch]); page.append(pg); line.append(ln); wid.append(w); inword = True
        elif ch == "%":
            pg += 1
        elif ch == "\n":
            ln += 1
        elif ch == "/":
            pass
        else:
            if inword:
                w += 1; inword = False
    def mk(lo, hi, label):
        sp, cur = [], None
        for i in range(lo, hi):
            if i == lo or wid[i] != wid[i - 1]:
                if cur is not None:
                    sp.append(cur)
                cur = [i - lo, i - lo + 1]
            else:
                cur[1] += 1
        if cur: sp.append(cur)
        # keep only words fully inside the unit
        full = []
        for a, b in sp:
            ga, gb = a + lo, b + lo
            okl = ga == 0 or wid[ga - 1] != wid[ga]
            okr = gb == len(runes) or wid[gb] != wid[gb - 1]
            if okl and okr:
                full.append((a, b))
        return (label, runes[lo:hi], full, lo)
    if not runes:
        return out
    out.append(mk(0, len(runes), f"sec{k}"))
    for key, arr, nm in ((page, page, "pg"), (line, line, "ln")):
        i = 0
        while i < len(runes):
            j = i
            while j < len(runes) and arr[j] == arr[i]:
                j += 1
            out.append(mk(i, j, f"sec{k}.{nm}{arr[i]}"))
            i = j
    return out


def stream_dec(c, key_at, sign, skip):
    out, j = [], 0
    for x in c:
        if skip and x == 0:
            out.append(0); continue
        out.append((x + sign * key_at(j)) % 29); j += 1
    return out


def recipes(c, goff, boff):
    at = lp.atbash(c)
    yield "plain", c
    yield "atbash", at
    for k in range(1, 29):
        yield f"shift{k}", [(x - k) % 29 for x in c]
        yield f"atbash+shift{k}", [(x + k) % 29 for x in at]
    for nm, K in (("DIVINITY", KD), ("FIRFUMFERENFE", KC)):
        for ph in range(len(K)):
            for sign in (-1, 1):
                for pre in (0, 1):
                    for skip in (0, 1):
                        src = at if pre else c
                        yield f"vig {nm} ph{ph} s{sign} at{pre} skip{skip}", stream_dec(src, lambda j: K[(j + ph) % len(K)], sign, skip)
    offs = [("o%d" % o, o) for o in range(0, 41)] + [("sec", goff), ("book", boff)]
    for on, o in offs:
        for sign in (-1, 1):
            for pre in (0, 1):
                for skip in (0, 1):
                    src = at if pre else c
                    yield f"totient {on}={o} s{sign} at{pre} skip{skip}", stream_dec(src, lambda j: TOT[j + o], sign, skip)


def score(p, spans):
    tot = hit = 0
    for a, b in spans:
        if b - a < 2:
            continue
        tot += b - a
        if tuple(p[a:b]) in DICT:
            hit += b - a
    return hit / tot if tot else 0.0, tot


def best(c, spans, goff, boff):
    b = (-1, None, None)
    for nm, p in recipes(c, goff, boff):
        sc, tot = score(p, spans)
        if sc > b[0]:
            b = (sc, nm, p)
    return b


rng = random.Random(3301)
book_start = {}
acc = 0
for k in range(len(secs)):
    book_start[k] = acc
    acc += sum(1 for ch in secs[k] if ch in RI)

P("Recipes per unit: plain, atbash, 28 shifts, 28 atbash+shift, Vigenere DIVINITY/FIRFUMFERENFE all phases x sign x atbash x F-skip,")
P("totient stream offsets 0-40 + section/book-continuing offset x sign x atbash x F-skip.  Score = share of runes in words (len>=2, fully inside the unit) that are dictionary words.")
P("\n== controls: solved sections (whole section, forward)")
for k in (0, 1, 2, 3, 4, 5, 6, 16, 17):
    lab, c, sp, lo = units(k)[0]
    sc, nm, p = best(c, sp, 0, book_start[k])
    P(f" {lab}: best {sc:.2f} by {nm}")

P("\n== unsolved units 7-15, forward and reversed; vs. shuffled control of the same unit")
rows = []
for k in range(7, 16):
    for lab, c, sp, lo in units(k):
        tot = sum(b - a for a, b in sp if b - a >= 2)
        if tot < 8:
            continue
        n = len(c)
        for d in ("fwd", "rev"):
            if d == "fwd":
                cc, ss = c, sp
            else:
                cc, ss = c[::-1], [(n - b, n - a) for a, b in sp]
            sc, nm, p = best(cc, ss, lo, book_start[k] + lo)
            sh = cc[:]; rng.shuffle(sh)
            scs, nms, _ = best(sh, ss, lo, book_start[k] + lo)
            rows.append((sc, scs, lab, d, nm, tot, lp.to_latin(p[:40])))
rows.sort(key=lambda r: -r[0])
real = [r[0] for r in rows]; ctrl = [r[1] for r in rows]
P(f"units tested: {len(rows)} (unit x direction)")
for th in (0.3, 0.4, 0.5, 0.6, 0.7):
    P(f"  units with best score >= {th}: real {sum(x >= th for x in real)}  shuffled control {sum(x >= th for x in ctrl)}")
P(f"  mean best real {sum(real) / len(real):.3f}  control {sum(ctrl) / len(ctrl):.3f}")
P("top 25 units:")
for r in rows[:25]:
    P(f"  {r[0]:.2f} (ctrl {r[1]:.2f}) {r[2]} {r[3]} words-runes {r[5]} {r[4]} :: {r[6]}")
P("whole sections:")
for r in rows:
    if "." not in r[2]:
        P(f"  {r[2]} {r[3]}: {r[0]:.2f} (ctrl {r[1]:.2f}) {r[4]}")
OUT.close()
