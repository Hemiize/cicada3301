"""Find quotation marks (pairs of short vertical bars at the top of a text line) on the 2014 page
images, and place each one in the transcription: page, text line, number of runes before it on
that line.  Images are read as data only.  Output: audit_quotes.txt"""
import sys, os
import numpy as np
from PIL import Image
from scipy import ndimage
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
D = os.path.join(ROOT, "downloads", "lp_pages")
OUT = open(os.path.join(ROOT, "audit_quotes.txt"), "w", encoding="utf-8")


def P(*a):
    print(*a, file=OUT, flush=True)


def analyse(name):
    a = np.asarray(Image.open(os.path.join(D, name)).convert("RGB")).astype(int)
    dark = (a[:, :, 0] < 110) & (a[:, :, 1] < 110) & (a[:, :, 2] < 110)
    red = (a[:, :, 0] > 150) & (a[:, :, 1] < 90) & (a[:, :, 2] < 90)
    ink = dark | red
    lab, n = ndimage.label(ink)
    objs = ndimage.find_objects(lab)
    comps = []
    for i, sl in enumerate(objs):
        h = sl[0].stop - sl[0].start; w = sl[1].stop - sl[1].start
        comps.append((sl[0].start, sl[0].stop, sl[1].start, sl[1].stop, h, w))
    hs = sorted(c[4] for c in comps if 60 < c[4] < 200)
    if not hs:
        return None
    H = hs[len(hs) // 2]
    # text lines from rune components (height ~ H, not huge drop caps / art)
    runes = [c for c in comps if 0.8 * H <= c[4] <= 1.25 * H and c[5] < 1.2 * H]
    tops = sorted(set(c[0] for c in runes))
    lines = []
    for c in sorted(runes, key=lambda c: c[0]):
        for L in lines:
            if abs(L["top"] - c[0]) < 0.3 * H:
                L["r"].append(c); break
        else:
            lines.append({"top": c[0], "r": [c]})
    lines = [L for L in lines if len(L["r"]) >= 3]
    lines.sort(key=lambda L: L["top"])
    bars = [c for c in comps if 0.2 * H <= c[4] <= 0.5 * H and c[5] <= 0.2 * H]
    quotes = []
    used = set()
    for i, b in enumerate(bars):
        if i in used:
            continue
        for j, b2 in enumerate(bars):
            if j <= i or j in used:
                continue
            if abs(b[0] - b2[0]) < 0.1 * H and 0 < abs(b[2] - b2[2]) < 0.35 * H:
                for li, L in enumerate(lines):
                    if -0.05 * H < b[0] - L["top"] < 0.4 * H:
                        x = min(b[2], b2[2])
                        before = sum(1 for r in L["r"] if (r[2] + r[3]) / 2 < x)
                        quotes.append((li, before, len(L["r"]), x))
                        used.update((i, j))
                        break
    return H, len(lines), quotes, [len(L["r"]) for L in lines]


for p in range(56):
    res = analyse(f"p{p}.jpg")
    if res is None:
        P(f"p{p}: no text"); continue
    H, nl, q, counts = res
    if q:
        P(f"p{p} (transcription page {p + 15}): H {H}, lines {nl}, runes/line {counts}; quotes (line index, runes before on line, runes on line, x): {q}")
    else:
        P(f"p{p}: lines {nl}, no quotes")
OUT.close()
