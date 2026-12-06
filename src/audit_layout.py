"""Audit of page / line layout of sections 7-15: lines per page, runes per line, page-boundary word
continuation, clause counts, the numbered list in section 14.  Output: audit_layout.txt"""
import sys, os, re
from collections import Counter
sys.path.insert(0, os.path.dirname(__file__))
import lp
ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = open(os.path.join(ROOT, "audit_layout.txt"), "w", encoding="utf-8")
RI = lp.RUNE_IDX


def P(*a):
    print(*a, file=OUT, flush=True)


raw = lp.load_raw()
# page list over the whole book with the section each page starts in
pages = []
sec = 0
cur = {"sec": [0], "lines": [], "raw": ""}
for line in raw.split("\n"):
    if line == "%":
        pages.append(cur); cur = {"sec": [sec], "lines": [], "raw": ""}; continue
    if line == "$":
        sec += 1
        if sec not in cur["sec"]:
            cur["sec"].append(sec)
        continue
    cur["raw"] += line + "\n"
    if any(c in RI for c in line) or re.search(r"[0-9]", line):
        cur["lines"].append(line)
pages.append(cur)
P("pages in transcription:", len(pages))
P("page | sections | text lines | runes | runes per line (full lines) | last char of page")
for i, p in enumerate(pages):
    rl = [sum(1 for c in l if c in RI) for l in p["lines"]]
    n = sum(rl)
    if not p["lines"]:
        continue
    last = p["lines"][-1].rstrip("/")[-1:] if p["lines"] else ""
    first = p["lines"][0][:1]
    P(f" p{i:2d} secs {p['sec']} lines {len(p['lines']):2d} runes {n:4d} rl {rl[:14]} first {first!r} last {last!r}")

# word continuation over page breaks inside 7-15
P("\nPage breaks inside sections 7-15: does a word run over the page break? (line ends with a rune = word continues)")
secs = raw.split("$")
for k in range(7, 16):
    s = secs[k]
    parts = s.split("%")
    cont = []
    for a, b in zip(parts, parts[1:]):
        aa = a.rstrip("\n/&")
        bb = b.lstrip("\n")
        if not aa.strip() or not bb.strip():
            continue
        cont.append((aa[-1] in RI, bb[0] in RI))
    P(f" sec {k}: page breaks {len(cont)}; prev page ends inside a word (last char rune): {sum(1 for x, y in cont if x)}; next page starts with rune: {sum(1 for x, y in cont if y)}")

# line ends: share ending mid-word
P("\nLine ends inside sections 7-15 that fall inside a word (rune before '/' and rune after newline):")
tot = mid = 0
for k in range(7, 16):
    ls = [l for l in secs[k].split("\n") if any(c in RI for c in l)]
    for a, b in zip(ls, ls[1:]):
        if not a.endswith("/"):
            continue
        tot += 1
        mid += a[-2] in RI and b[0] in RI
P(f"  {mid} of {tot} line ends")

# clauses
P("\nClauses ('.') per section and word-length patterns of the first clause:")
for k in range(7, 16):
    t = secs[k].replace("/\n", "").replace("\n", "").replace("%", "")
    cl = [c for c in re.split(r"\.", t) if any(ch in RI for ch in c)]
    P(f" sec {k}: {t.count('.')} full stops, {len(cl)} clauses; first clause lengths {[sum(1 for ch in w if ch in RI) for w in re.split(r'[-&$0-9]+', cl[0]) if any(ch in RI for ch in w)]}")

P("\nSection 14 numbered list: text around each number")
t = secs[14].replace("/\n", "").replace("\n", "").replace("%", "")
for m in re.finditer(r"(?<![0-9A-Za-z])[0-9]+(?![0-9A-Za-z])", t):
    pre = t[max(0, m.start() - 25):m.start()]
    post = t[m.end():m.end() + 60]
    P(f"  {m.group()}: ...{pre}[{m.group()}]{post}...")
# clause word lengths of list items
items = re.split(r"(?<=[-.&])([1-5])-", t)
P("  list item word lengths (up to next '.' / number):")
for m in re.finditer(r"([1-5])-([^0-9]*?)(?=[1-5]-|$)", t):
    body = m.group(2)
    cls = body.split(".")
    P(f"   item {m.group(1)}: clauses {[[sum(1 for ch in w if ch in RI) for w in c.split('-') if any(ch in RI for ch in w)] for c in cls][:4]}")

P("\nSection 9 literal 7 context:")
t9 = secs[9].replace("/\n", "").replace("\n", "").replace("%", "")
i = t9.index("7")
P("  ", t9[i - 60:i + 60])
P("  word lengths around:", [sum(1 for ch in w if ch in RI) for w in re.split(r"[-.]", t9[i - 60:i + 60])])

P("\nSolved-page numbered list (section 4) for comparison:")
t4 = secs[4].replace("/\n", "").replace("\n", "").replace("%", "")
for m in re.finditer(r"(?<![0-9])[0-9]+(?![0-9])", t4):
    P("  ", m.group(), lp.render(t4[m.end():m.end() + 120], lp.idx(t4[m.end():m.end() + 120])))
OUT.close()
