"""All section, paragraph and page starts in the unsolved sections 7-15 as rune offsets inside each
section, plus the visual facts read from the 2014 page images (titled segment starts, red text,
quote marks, the unmarked paragraph marker on p38).  Then per-segment statistics for the segmentation
corrected by the images.  Output: audit_segments.txt (machine-readable part first, lines starting
with '#' are comments)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = open(os.path.join(ROOT, "audit_segments.txt"), "w", encoding="utf-8")
RI = lp.RUNE_IDX


def P(*a):
    print(*a, file=OUT, flush=True)


raw = lp.load_raw()
S = lp.sections(raw)
# global page index at the start of each section
pg_at = []
pg = 0
for s in S:
    pg_at.append(pg)
    pg += s.count("%")

starts = []          # (sec, offset, tpage, kind)
runes_of = {}
page_line_off = {}   # (tpage) -> list of rune offsets of each text line start (section-relative)
for k in range(7, 16):
    s = S[k]
    off = 0; page = pg_at[k]
    runes = []
    pend_par = False; pend_page = False; first = True
    for ln in s.split("\n"):
        if ln == "%":
            page += 1; pend_page = True; continue
        if ln == "&":
            pend_par = True; continue
        n = [RI[c] for c in ln if c in RI]
        if not n:
            continue
        if first:
            starts.append((k, 0, page, "section start")); first = False
        if pend_par and off > 0:
            starts.append((k, off, page, "paragraph"))
        if pend_page and off > 0:
            starts.append((k, off, page, "page start"))
        pend_par = pend_page = False
        page_line_off.setdefault(page, []).append((k, off, len(n)))
        runes += n; off += len(n)
    runes_of[k] = runes
assert all(lp.idx(S[k]) == runes_of[k] for k in range(7, 16))

# image-verified titled starts (drop cap + red title clause), image page -> transcription page +15
TITLED = {(7, 0), (8, 0), (9, 0), (10, 0), (11, 0), (12, 0), (13, 0), (14, 0), (15, 0)}
TITLED_PARA = {"section 8 paragraph on image p3 (red title (3))": 3,
               "section 8 paragraph on image p6 (red title (4,1,4,2))": 6,
               "section 13 paragraph on image p33 (red title (2,8))": 33,
               "section 14 paragraph on image p39 (red title (3))": 39,
               "section 15 paragraph on image p54 (red title (1,8))": 54}
para_starts = [(k, o, p) for k, o, p, kind in starts if kind == "paragraph"]
titled_para = set()
for desc, ip in TITLED_PARA.items():
    hit = [(k, o, p) for k, o, p in para_starts if p == ip + 15]
    assert len(hit) == 1, (desc, hit)
    titled_para.add(hit[0][:2])

P("# section offset page kind   (offset = rune offset inside the section; page = transcription page index,")
P("#  image file pN.jpg = page N+15; kind 'section start' = '$' start, 'paragraph' = '&' start,")
P("#  'page start' = '%' start; '+titled' = drop cap + red title seen on the page image)")
for k, o, p, kind in sorted(starts, key=lambda t: (t[0], t[1], t[3] != "section start")):
    tag = ""
    if kind == "section start" or (kind == "paragraph" and (k, o) in titled_para):
        tag = "+titled"
    P(f"{k} {o} {p} {kind.replace(' ', '_')}{tag}")


def img_off(ip, line, before):
    """section and offset of rune number `before` on image line `line` of image page ip"""
    L = page_line_off[ip + 15][line]
    return L[0], L[1] + before


P("# visual marks not encoded in the transcription (from the images; quote offsets are +-1 rune):")
t = S[14]; o38 = len(lp.idx(t[:t.find("ᚫᛞᛟᚫᛟᛗ")]))
P(f"14 {o38} {38 + 15} red_paragraph_marker_in_margin(p38,paragraph after list item 5)")
t = S[15]; i = t.find("ᛈᚾ."); j = t.rfind(".ᛏ/", 0, i)
P(f"15 {len(lp.idx(t[:j]))} {53 + 15} red_text_start(p53,last 3 lines,runs to offset {len(lp.idx(t[:i])) + 2})")
L7 = page_line_off[7 + 15][-1]
P(f"{L7[0]} {L7[1]} {7 + 15} red_centred_line_start(p7,last line,{L7[2]} runes)")
QUOTES = {6: [(9, 15)], 7: [(0, 11)], 22: [(3, 15), (4, 11)], 40: [(3, 17), (4, 9), (8, 2), (10, 17)],
          42: [(2, 19), (5, 19)], 43: [(0, 23)], 53: [(2, 9), (5, 13)]}
for ip, qs in QUOTES.items():
    for li, b in qs:
        k, o = img_off(ip, li, b)
        P(f"{k} {o} {ip + 15} quote_mark(p{ip},line {li},after rune {b})")

# corrected segmentation: titled starts become segment starts
P("#")
P("# per-segment statistics, segmentation = all titled starts (section starts + 5 titled paragraphs)")
P("# sec start end runes words doubles(adjacent equal, within segment) first-clause word lengths")
cuts = {}
for k, o in sorted(TITLED | titled_para):
    cuts.setdefault(k, []).append(o)
for k in range(7, 16):
    s = S[k]
    # word lengths with offsets
    words = []; cur = 0; w = 0; clause_starts = []
    text = s.replace("/", "").replace("%", "").replace("&", "").replace("\n", "")
    off = 0
    wl = []
    for ch in text:
        if ch in RI:
            w += 1; off += 1
        elif ch in "-.":
            if w:
                wl.append((off - w, w)); w = 0
            if ch == ".":
                wl.append((off, "."))
    if w:
        wl.append((off - w, w))
    r = runes_of[k]
    bounds = sorted(cuts[k]) + [len(r)]
    for a, b in zip(bounds, bounds[1:]):
        seg = r[a:b]
        dbl = sum(1 for x, y in zip(seg, seg[1:]) if x == y)
        ws = [x for x in wl if x[1] != "." and a <= x[0] < b]
        first = []
        for x in wl:
            if x[0] < a:
                continue
            if x[1] == ".":
                if first: break
                continue
            first.append(x[1])
        P(f"# s{k} [{a},{b}) runes {b - a} words {len(ws)} doubles {dbl} ({dbl / max(1, b - a - 1):.2%}) first clause {first[:10]}")
OUT.close()
