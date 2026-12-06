"""Key material from the archive: OutGuess blobs, signed hex messages, onion hex
strings. Mappings: byte mod 29 and base-29 digits. Every offset, every page."""
import sys, os, re, glob
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as win
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
from deep_offset_sweep import LOGA, H, N

D = os.path.join(os.path.dirname(__file__), "..", "data", "outguess")
SRC = {}
for f in sorted(glob.glob(os.path.join(D, "*.txt"))):
    name = os.path.basename(f)[:-4]
    b = open(f, "rb").read()
    if sum(32 <= x < 127 or x in (9, 10, 13) for x in b) / max(1, len(b)) < 0.9:
        SRC["blob " + name] = [b]
    else:
        t = b.decode("latin-1")
        body = t.split("-----BEGIN PGP SIGNATURE")[0]
        hexes = re.findall(r"(?:[0-9a-f]{40,}\s*)+", body)
        SRC["hex " + name] = [bytes.fromhex(re.sub(r"\s", "", h)[: len(re.sub(r"\s", "", h)) // 2 * 2]) for h in hexes]


def base29(b, little=False):
    v = int.from_bytes(b, "little" if little else "big"); out = []
    while v:
        out.append(v % 29); v //= 29
    return out[::-1]


STREAMS = {}
for name, parts in SRC.items():
    for i, b in enumerate(parts):
        if len(b) < 70:
            continue
        STREAMS[f"{name}#{i} byte%29"] = np.frombuffer(b, dtype=np.uint8).astype(np.int64) % 29
        if len(b) <= 40000:
            STREAMS[f"{name}#{i} base29"] = np.array(base29(b), dtype=np.int64)
            STREAMS[f"{name}#{i} base29 rev"] = np.array(base29(b)[::-1], dtype=np.int64)


def bscore(P):
    return LOGA[P[:, :-1], P[:, 1:]].sum(1)


def sweep(c):
    best = (-1e9, "")
    c1, c2 = c[:H], c[H:2 * H]
    for name, st in STREAMS.items():
        if len(st) < 2 * H + 4:
            continue
        W = win(st, H)
        for sign in (1, -1):
            for atb in (0, 1):
                P1 = (c1[None, :] - sign * W) % N; P2 = (c2[None, :] - sign * W) % N
                if atb:
                    P1, P2 = N - 1 - P1, N - 1 - P2
                s1, s2 = bscore(P1), bscore(P2)
                n = len(s1) - H - 2
                tot = s1[:n] + np.maximum(np.maximum(s2[H:H + n], s2[H + 1:H + 1 + n]), s2[H + 2:H + 2 + n])
                o = int(tot.argmax())
                if tot[o] > best[0]:
                    best = (float(tot[o]), f"{name} off={o} sign={sign:+d} atb={atb}: {lp.to_latin(list(P1[o]))}")
    return best


if __name__ == "__main__":
    print(len(STREAMS), "streams, total length", sum(len(v) for v in STREAMS.values()))
    for k in range(7, 16):
        for j, pg in enumerate(S[k].split("%")):
            if len(lp.idx(pg)) >= 60:
                sc, desc = sweep(np.array(lp.idx(pg)[:60]))
                print(f"sec {k:2d} page {j:2d}: best {sc:7.1f}  {desc[:100]}"); sys.stdout.flush()
