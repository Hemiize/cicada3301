"""Inventory of the 2014 page images p0-p55 (unsolved part): red ink per text line, large red
drop caps, and contact sheets for viewing.  Images are read as data only.
Output: audit_page_images.txt and contact sheets in the scratch folder given as argv[1]."""
import sys, os
from PIL import Image
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
D = os.path.join(ROOT, "downloads", "lp_pages")
SCR = sys.argv[1]
OUT = open(os.path.join(ROOT, "audit_page_images.txt"), "w", encoding="utf-8")


def P(*a):
    print(*a, file=OUT, flush=True)


thumbs = []
for p in range(56):
    im = Image.open(os.path.join(D, f"p{p}.jpg")).convert("RGB")
    W, H = im.size
    sm = im.resize((W // 4, H // 4))
    w, h = sm.size
    px = sm.load()
    rows_red, rows_blk = [], []
    for y in range(h):
        r = b = 0
        for x in range(w):
            R, G, B = px[x, y]
            if R > 150 and G < 90 and B < 90:
                r += 1
            elif R < 90 and G < 90 and B < 90:
                b += 1
        rows_red.append(r); rows_blk.append(b)
    # group red rows into bands
    bands, cur = [], None
    for y, r in enumerate(rows_red):
        if r > 2:
            if cur is None: cur = [y, y, 0]
            cur[1] = y; cur[2] += r
        elif cur is not None and y - cur[1] > 3:
            bands.append(cur); cur = None
    if cur: bands.append(cur)
    desc = []
    for y0, y1, tot in bands:
        xs = [x for y in range(y0, y1 + 1) for x in range(w) if (lambda c: c[0] > 150 and c[1] < 90 and c[2] < 90)(px[x, y])]
        desc.append(f"y {y0 * 4}-{y1 * 4} (h {(y1 - y0) * 4}) x {min(xs) * 4}-{max(xs) * 4} px {tot}")
    P(f"p{p}: red bands {len(bands)}: " + "; ".join(desc))
    thumbs.append(im.resize((300, 450)))
for s in range(0, 56, 8):
    sheet = Image.new("RGB", (300 * 4, 450 * 2), "white")
    for i, t in enumerate(thumbs[s:s + 8]):
        sheet.paste(t, ((i % 4) * 300, (i // 4) * 450))
    sheet.save(os.path.join(SCR, f"sheet_{s:02d}.png"))
OUT.close()
