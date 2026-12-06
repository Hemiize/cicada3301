"""Independent audit of the transcription, section split, rune table and headline statistics.
Does not import lp.py for parsing; uses its own rune table (from Unicode code points) and only
compares with lp at the end.  Output: audit_foundations.txt"""
import sys, os, re, math, random
from collections import Counter
sys.path.insert(0, os.path.dirname(__file__))
ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = open(os.path.join(ROOT, "audit_foundations.txt"), "w", encoding="utf-8")


def P(*a):
    print(*a, file=OUT, flush=True)


# own Gematria Primus table, standard order (Unicode code points)
CPS = [0x16A0, 0x16A2, 0x16A6, 0x16A9, 0x16B1, 0x16B3, 0x16B7, 0x16B9, 0x16BB, 0x16BE,
       0x16C1, 0x16C4, 0x16C7, 0x16C8, 0x16C9, 0x16CB, 0x16CF, 0x16D2, 0x16D6, 0x16D7,
       0x16DA, 0x16DD, 0x16DF, 0x16DE, 0x16AA, 0x16AB, 0x16A3, 0x16E1, 0x16E0]
LAT = "F U TH O R C G W H N I J EO P X S T B E M L NG OE D A AE Y IA EA".split()
PR = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109]
RI = {chr(c): i for i, c in enumerate(CPS)}
assert len(RI) == 29

import lp
P("== 2. rune table")
P("lp table identical to independent table:", all(lp.RUNE_IDX.get(chr(c)) == i for i, c in enumerate(CPS)),
  "| lp LAT same:", lp.LAT == LAT, "| lp PRIME same:", lp.PRIME == PR)
P("primes are the first 29 primes:", PR == lp.primes(29))

raw = open(os.path.join(ROOT, "data", "lp_master.txt"), encoding="utf-8").read()
start = min(i for i, ch in enumerate(raw) if ch in RI)
legend, body = raw[:start], raw[start:]
ch = Counter(body)
P("character inventory of the body (non-rune):")
for k, v in sorted(ch.items(), key=lambda x: -x[1]):
    if k not in RI:
        P(f"   {k!r} U+{ord(k):04X} {v}")
other = [k for k in ch if k not in RI and not k.isdigit() and not k.isalpha() and k not in "-./&$%\n§"]
P("unexpected symbols:", other)
P("rune counts in whole body:", sum(v for k, v in ch.items() if k in RI), "of 29 runes present:", sum(1 for k in ch if k in RI))

secs = body.split("$")
P("\n== 1. section split: number of '$' segments:", len(secs))
for k, s in enumerate(secs):
    n = sum(1 for c in s if c in RI)
    P(f" sec {k:2d}: runes {n:5d}  pages(%) {s.count('%'):3d}  lines(/) {s.count('/'):4d}  para(&) {s.count('&')}  chap(§) {s.count(chr(167))}  head {s.strip()[:20]!r}")

# ---- 2b. non-rune tokens in 7..15 with positions
P("\n== 2b. non-rune tokens inside sections 7-15 (rune offset in section, page#, line#)")
for k in range(7, 16):
    s = secs[k]
    pos = 0; page = 0; line = 0
    toks = []
    for m in re.finditer(r"[0-9A-Za-z]+|.", s, re.S):
        t = m.group()
        if t in RI:
            pos += 1
        elif t == "%":
            page += 1
        elif t == "\n":
            line += 1
        elif t in "-./&$":
            pass
        else:
            toks.append((t, pos, page, line))
    if len(toks) > 20:
        P(f" sec {k}: {len(toks)} tokens, first {toks[:3]}, last {toks[-2:]}; distinct chars {sorted(set(''.join(t[0] for t in toks)))}")
    else:
        P(f" sec {k}: {toks}")
    # doubled separators / odd sequences
    odd = [(m.start(), m.group()) for m in re.finditer(r"--|\.\.|-\.|\.-|-/\n-|/\n/|%%|/[^\n]|[^/\n&$%]\n", s)]
    P(f"   odd separator sequences: {len(odd)} {odd[:12]}")
    lines = [l for l in s.split("\n") if any(c in RI for c in l)]
    noslash = [i for i, l in enumerate(lines) if not l.endswith("/")]
    P(f"   rune lines {len(lines)}; lines not ending in '/': {len(noslash)} {[lines[i][-6:] for i in noslash[:8]]}")

# ---- 3. headline stats
P("\n== 3. headline statistics (sections 7-15)")
un = "$".join(secs[7:16])
c = [RI[x] for x in un if x in RI]
P("runes:", len(c))


def spans(text):
    out, pos, cur = [], 0, None
    for x in text:
        if x in RI:
            if cur is None: cur = pos
            pos += 1
        elif x in "/\n%":
            continue
        else:
            if cur is not None: out.append((cur, pos)); cur = None
    if cur is not None: out.append((cur, pos))
    return out


sp = spans(un)
P("words (line ends transparent):", len(sp))
sp_line = []
pos = 0; cur = None
for x in un:
    if x in RI:
        if cur is None: cur = pos
        pos += 1
    else:
        if cur is not None: sp_line.append((cur, pos)); cur = None
P("words if line ends break words:", len(sp_line))
# are there words crossing a page mark?
dbl = sum(1 for a, b in zip(c, c[1:]) if a == b)
P(f"doubles over the whole concatenated stream: {dbl} = {dbl / (len(c) - 1):.4%}  (chance 1/29 = {1 / 29:.2%}, expected {(len(c) - 1) / 29:.0f})")
dbl_in = 0
for k in range(7, 16):
    cc = [RI[x] for x in secs[k] if x in RI]
    dbl_in += sum(1 for a, b in zip(cc, cc[1:]) if a == b)
P("doubles counted inside sections only:", dbl_in)
cnt = Counter(c)
exp = len(c) / 29
chi = sum((cnt[i] - exp) ** 2 / exp for i in range(29))
P("rune counts:", [cnt[i] for i in range(29)], f"chi2={chi:.1f} (28 dof)")
ioc = sum(v * (v - 1) for v in cnt.values()) / (len(c) * (len(c) - 1)) * 29
P(f"IoC*29 = {ioc:.4f}")
# within-word coincidences at distance d
P("within-word coincidence rate by distance d (pairs inside one word):")
for d in range(1, 10):
    n = h = 0
    for a, b in sp:
        for i in range(a, b - d):
            n += 1; h += c[i] == c[i + d]
    P(f"   d={d}: {h}/{n} = {h / max(1, n):.4f}  (chance {1 / 29:.4f}, z={(h - n / 29) / math.sqrt(n / 29 * 28 / 29) if n else 0:+.2f})")
P("all-text coincidence by distance (not restricted to words):")
for d in range(1, 10):
    n = len(c) - d; h = sum(1 for i in range(n) if c[i] == c[i + d])
    P(f"   d={d}: {h}/{n} = {h / n:.4f} z={(h - n / 29) / math.sqrt(n / 29 * 28 / 29):+.2f}")
P("same, across word boundaries only (pairs in different words):")
wid = [None] * len(c)
for j, (a, b) in enumerate(sp):
    for i in range(a, b): wid[i] = j
for d in range(1, 10):
    n = h = 0
    for i in range(len(c) - d):
        if wid[i] != wid[i + d]:
            n += 1; h += c[i] == c[i + d]
    P(f"   d={d}: {h}/{n} = {h / n:.4f} z={(h - n / 29) / math.sqrt(n / 29 * 28 / 29):+.2f}")
OUT.close()
