"""Are the runes digits instead of letters?  The steps between neighbouring runes are almost never
zero, so they could be base-28 digits (step - 1); the runes themselves could be base-29 digits.
A long number written in another base has even digits whatever the bytes behind it are, so flat
rune counts do not exclude plain data behind such a number.
For every unit (whole text, section, page, line, clause, word), both digit sources and both digit
orders the digit string is read as one integer and written out as bytes.  Tested on the bytes of
all units of a kind together: evenness of the byte counts (chi-square), share of printable ASCII,
share of bytes below 128, longest printable run - each against 200 random digit strings of the
same lengths (the leading byte of a number is never even, so only the simulation is a fair null).
For the whole text and the sections the first bytes are printed and compared with file signatures."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from solved import S
from words2 import word_spans2
rng = np.random.default_rng(2)
N = 29
MAGIC = {b"\x1f\x8b": "gzip", b"BZh": "bzip2", b"\xfd7zXZ": "xz", b"PK\x03\x04": "zip", b"\xff\xd8\xff": "jpeg", b"\x89PNG": "png", b"GIF8": "gif", b"%PDF": "pdf", b"-----": "armor",
         b"Salted__": "openssl", b"\x85": "pgp pkesk (old)", b"\x8c": "pgp skesk (old)", b"\xc1": "pgp pkesk (new)", b"\xc3": "pgp skesk (new)", b"7z\xbc\xaf": "7z", b"Rar!": "rar", b"OggS": "ogg", b"\x00\x00\x00": "zeros"}


def units():
    out = {"whole": [], "section": [], "page": [], "line": [], "clause": [], "word": []}
    whole = []
    for k in range(7, 16):
        t = S[k]; r = lp.idx(t); whole += r; out["section"].append(np.array(r))
        cur = {"page": [], "line": [], "clause": []}; n = 0
        for ch in t:
            if ch in lp.RUNE_IDX:
                v = lp.RUNE_IDX[ch]
                for u in cur:
                    cur[u].append(v)
            else:
                for u, marks in (("page", "%"), ("line", "/"), ("clause", ".")):
                    if ch in marks and cur[u]:
                        out[u].append(np.array(cur[u])); cur[u] = []
        for u in cur:
            if cur[u]:
                out[u].append(np.array(cur[u]))
        ra = np.array(r)
        for a, b in word_spans2(t):
            out["word"].append(ra[a:b])
    out["whole"] = [np.array(whole)]
    return out


def to_bytes(d, base, msb_first):
    if len(d) == 0:
        return b""
    v = 0
    seq = d if msb_first else d[::-1]
    for x in seq:
        v = v * base + int(x)
    n = max(1, (v.bit_length() + 7) // 8)
    return v.to_bytes(n, "big")


def digits(u, src):
    if src == "runes":
        return u, 29
    st = (u[1:] - u[:-1]) % N; st = st[st > 0] - 1
    return st, 28


def measures(bs):
    a = np.frombuffer(bs, dtype=np.uint8)
    if len(a) == 0:
        return (0, 0, 0, 0)
    h = np.bincount(a, minlength=256); e = len(a) / 256
    pr = (a >= 32) & (a <= 126); run = best = 0
    for x in pr:
        run = run + 1 if x else 0; best = max(best, run)
    return (float(((h - e) ** 2 / e).sum()), float(pr.mean()), float((a < 128).mean()), best)


U = units()
print(f"{'unit':8s} {'digits':6s} {'order':9s} {'bytes':>6s}   byte chi-square        printable        below 128        longest printable run")
worst = []
for un in ("whole", "section", "page", "line", "clause", "word"):
    for src in ("runes", "steps"):
        for msb in (True, False):
            if un == "word" and src == "steps":
                continue
            ds = [digits(u, src) for u in U[un]]; base = ds[0][1]
            bs = b"".join(to_bytes(d, base, msb) for d, _ in ds)
            real = measures(bs)
            sims = []
            for _ in range(200 if un != "whole" else 60):
                sims.append(measures(b"".join(to_bytes(rng.integers(0, base, len(d)), base, msb) for d, _ in ds)))
            sims = np.array(sims); z = [(real[i] - sims[:, i].mean()) / (sims[:, i].std() + 1e-12) for i in range(4)]
            worst.append((max(abs(v) for v in z), un, src, msb))
            print(f"{un:8s} {src:6s} {'first=hi' if msb else 'first=lo':9s} {len(bs):6d}   {real[0]:7.1f} (z {z[0]:+5.2f})   {real[1]:.3f} (z {z[1]:+5.2f})   {real[2]:.3f} (z {z[2]:+5.2f})   {real[3]:3d} (z {z[3]:+5.2f})")
            if un in ("whole", "section"):
                for i, (d, _) in enumerate(ds):
                    b = to_bytes(d, base, msb)
                    for off in (0, 1):
                        for m, nm in MAGIC.items():
                            if len(m) >= 2 and b[off:off + len(m)] == m:
                                print(f"      signature {nm} at byte {off} of unit {i}")
                if un == "whole":
                    b = to_bytes(ds[0][0], base, msb); print("      first bytes:", b[:20].hex(" "), "| last:", b[-8:].hex(" "))
print("largest |z| over all rows:", max(worst)[0].round(2), max(worst)[1:])
