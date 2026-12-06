"""Crop a region of a downloaded page image for close reading (image read as data only).
Usage: audit_crop.py page.jpg x0 y0 x1 y1 out.png   (coordinates in original pixels)"""
import sys, os
from PIL import Image
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
src = os.path.join(ROOT, "downloads", "lp_pages", sys.argv[1])
x0, y0, x1, y1 = map(int, sys.argv[2:6])
out = sys.argv[6]
im = Image.open(src)
im.crop((x0, y0, x1, y1)).save(out)
print(im.size, "->", out)
