"""The 256-byte block written in base 60 inside section 15 (pages before the last
rune pages) as key material. Mappings: byte mod 29, bytes < 232 mod 29 (rejection),
base-29 digits of the 2048-bit number (big- and little-endian), byte pairs, nibbles
combined; forwards and backwards. Slid over every rune position of the unsolved text
at every key offset (both signs), and with all 29 shifts at page starts."""
import sys, os, re
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as win
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
from shift_sweep import LT, N
from deep_offset_sweep import LOGA

A = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
blk = S[15][S[15].index("3N-3p"):]
blk = blk[:blk.index("&")]
TOK = re.findall(r"[0-9A-Za-z]{2}", blk)
if "--fix" in sys.argv:          # reading of three unclear glyphs taken from the susurr.app image audit
    for i, t in ((45, "1l"), (50, "0l"), (246, "3I")):
        TOK[i] = t
    blk = "-".join(TOK)
VALS = [A.index(x[0]) * 60 + A.index(x[1]) for x in TOK]
assert len(VALS) == 256 and max(VALS) < 256
B = bytes(VALS)


def b29(v):
    ds = []
    while v:
        ds.append(v % N); v //= N
    return ds[::-1]


KEYS = {
    "byte mod 29": [b % N for b in B],
    "bytes<232 mod 29": [b % N for b in B if b < 232],
    "base-29 digits (big-endian)": b29(int.from_bytes(B, "big")),
    "base-29 digits (little-endian)": b29(int.from_bytes(B, "little")),
    "base-60 digits mod 29": [d % N for x in re.findall(r"[0-9A-Za-z]{2}", blk) for d in (A.index(x[0]), A.index(x[1]))],
    "byte pairs mod 29": [(B[i] * 256 + B[i + 1]) % N for i in range(0, 256, 2)],
    "byte sums cumulative": list(np.cumsum(VALS) % N),
    "columns (8 per row) read down": [VALS[r * 8 + c] % N for c in range(8) for r in range(32)],
}
KEYS.update({k + " reversed": v[::-1] for k, v in list(KEYS.items())})
L = 40

if __name__ == "__main__":
    U, starts, pos = [], [], 0
    for k in range(7, 16):
        for pg in S[k].split('%'):
            c = lp.idx(pg)
            if c:
                starts.append((k, pos, len(c))); U += c; pos += len(c)
    U = np.array(U)
    after = sum(len(lp.idx(S[k])) for k in range(7, 15)) + 2474
    print("unsolved runes", len(U), "| block sits after global rune", after)
    CW = win(U, L)                                   # every text window
    from fingerprint import english_corpus
    eng = np.array(english_corpus(3000)[1000:1000 + L])
    ctrl = (eng + np.array(KEYS["base-29 digits (big-endian)"][100:100 + L])) % N
    best_all = (-1e9, "")
    for name, key in KEYS.items():
        key = np.array(key)
        if len(key) < L:
            continue
        KW = win(key, L)                             # every key window
        best = (-1e9, "")
        for sign in (1, -1):
            for o in range(len(KW)):
                P = (CW - sign * KW[o][None, :]) % N
                sc = LOGA[P[:, :-1], P[:, 1:]].sum(1)
                i = int(sc.argmax())
                if sc[i] > best[0]:
                    best = (float(sc[i]), f"text pos {i} key off {o} sign {sign:+d}: {lp.to_latin(list(P[i]))}")
        if name == "base-29 digits (big-endian)":
            P = (ctrl[None, :] - KW) % N
            sc = LOGA[P[:, :-1], P[:, 1:]].sum(1)
            print(f"control: score {sc.max():.1f} at key off {int(sc.argmax())} (expected 100)")
        print(f"{name} ({len(key)} values): best {best[0]:.1f}  {best[1]}"); sys.stdout.flush()
        best_all = max(best_all, best)
    eng40 = [LOGA[e[:-1], e[1:]].sum() for e in win(np.array(english_corpus(20000)), L)[::40]]
    print(f"English {L}-rune windows score {np.mean(eng40):.1f} +- {np.std(eng40):.1f}")
    # with all 29 shifts at page starts and right after the block, key offset 0..20
    best = (-1e9, "")
    places = [(f"sec {k} page start", p) for k, p, n in starts if n >= L] + [("after block", after)]
    for name, key in KEYS.items():
        key = np.array(key)
        for label, p in places:
            c = U[p:p + L]
            for o in range(0, min(21, len(key) - L)):
                for cs in (1, -1):
                    for sg in (1, -1):
                        P = (cs * c + sg * key[o:o + L]) % N
                        flat = P[:-1] * N + P[1:]
                        sc = LT[:, flat].sum(1)
                        t = int(sc.argmax())
                        if sc[t] > best[0]:
                            best = (float(sc[t]), f"{name} at {label} (pos {p}) key off {o} c{cs:+d} s{sg:+d} shift {t}: {lp.to_latin(list((P + t) % N))}")
    print("with shifts at page starts:", round(best[0], 1), best[1])
