"""Every paragraph ('&' unit) of the book: section, page, whether it starts a page, length of its
first lines relative to full lines (drop-cap indent), first clause word lengths.  Purpose: check
whether the '$' section marks agree with visual section starts.  Output: audit_paragraphs.txt"""
import sys, os, re, statistics
sys.path.insert(0, os.path.dirname(__file__))
import lp
ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = open(os.path.join(ROOT, "audit_paragraphs.txt"), "w", encoding="utf-8")
RI = lp.RUNE_IDX


def P(*a):
    print(*a, file=OUT, flush=True)


raw = lp.load_raw()
lines = raw.split("\n")
sec = 0; page = 0
para = None
paras = []
newpage = True
for ln in lines:
    if ln == "%":
        page += 1; newpage = True; continue
    if ln == "$":
        sec += 1; continue
    if ln == "&":
        if para: paras.append(para)
        para = None; continue
    if ln == "§" or not ln.strip():
        continue
    if para is None:
        para = {"sec": sec, "page": page, "pagestart": newpage, "lines": [], "text": ""}
    para["lines"].append(sum(1 for c in ln if c in RI))
    para["text"] += ln.rstrip("/")
    newpage = False
if para: paras.append(para)

full = [n for p in paras for n in p["lines"] if n >= 15]
med = statistics.median(full)
P(f"median full line = {med} runes")
P("sec page pgstart | first 3 lines | indent score (sum of med-len over first 3 lines) | runes | first clause word lengths | first words latin (raw runes)")
for p in paras:
    first3 = p["lines"][:3]
    ind = sum(med - x for x in first3) if len(p["lines"]) >= 4 else None
    t = p["text"]
    fc = t.split(".")[0]
    wl = [sum(1 for c in w if c in RI) for w in re.split(r"[-]", fc) if any(c in RI for c in w)]
    n = sum(p["lines"])
    P(f" s{p['sec']:2d} p{p['page']:2d} {'NEWPAGE' if p['pagestart'] else '       '} {str(first3):16s} ind {ind if ind is not None else '-':>5} runes {n:5d} fc {wl[:8]} {lp.to_latin(lp.idx(fc))[:30]}")
OUT.close()
