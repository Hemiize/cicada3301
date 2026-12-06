"""Isomorphs: stretches of cipher text with the same PATTERN of repeated runes.
If the alphabets are slid or rotated copies of one mixed alphabet (disk, rotor, Quagmire, any
c = T[U[p] + k]) and a piece of plaintext comes back while the key differs by a constant - or if
stretches are enciphered with one alphabet each - the two cipher stretches show the same repeat
pattern although no rune agrees.  The period and repeat tests of the earlier rounds only looked at
equal runes, not at equal patterns.
For every window length L the signature of a window is, per place, the distance back to the last
equal rune inside the window (0 if none).  Counted: pairs of windows with the same signature that
carry at least M repeats (windows that overlap are left out).
Null: random texts with the same length and the same share of doubled runes (2,000 texts).
Control: English, a new mixed alphabet every 30 runes (flat counts, isomorphs between stretches).
Usage: isomorph_scan.py"""
import sys, os, time
from collections import defaultdict
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from solved import S
N = 29
rng = np.random.default_rng(77)
LS = (8, 10, 12, 14, 16, 18, 20, 24, 28, 32, 40)
MINREP = {8: 3, 10: 3, 12: 3, 14: 4, 16: 4, 18: 5, 20: 5, 24: 6, 28: 7, 32: 8, 40: 10}


def sigs(c, L):
    """signature per start position: tuple of back-distances, and number of repeats"""
    n = len(c); back = np.zeros((n, ), dtype=np.int64)
    last = {}
    prev = np.full(n, -1)
    for i, x in enumerate(c):
        prev[i] = last.get(int(x), -1); last[int(x)] = i
    out = {}
    d = np.arange(n) - prev            # distance to previous equal rune (large if none)
    d[prev < 0] = 10 ** 6
    win = np.lib.stride_tricks.sliding_window_view(d, L)
    off = np.arange(L)[None, :]
    w = np.where(win <= off, win, 0)   # only repeats inside the window count
    rep = (w > 0).sum(1)
    return w, rep


def count(c, L, m, detail=False):
    w, rep = sigs(c, L)
    idx = np.nonzero(rep >= m)[0]
    groups = defaultdict(list)
    for i in idx:
        groups[w[i].tobytes()].append(int(i))
    pairs = 0; found = []
    for g in groups.values():
        if len(g) < 2:
            continue
        for a in range(len(g)):
            for b in range(a + 1, len(g)):
                if g[b] - g[a] >= L:
                    pairs += 1
                    if detail:
                        found.append((g[a], g[b]))
    return (pairs, found) if detail else pairs


def null_text(n, pdbl):
    c = np.empty(n, dtype=np.int64); c[0] = rng.integers(0, N)
    step = np.where(rng.random(n) < pdbl, 0, rng.integers(1, N, n))
    return np.cumsum(np.concatenate([[c[0]], step[1:]])) % N


if __name__ == "__main__":
    t0 = time.time()
    C = np.concatenate([np.array(lp.idx(S[k])) for k in range(7, 16)]); n = len(C)
    pdbl = float((C[1:] == C[:-1]).mean())
    print(f"{n} runes, doubles {pdbl:.4f}")
    real = {L: count(C, L, MINREP[L], True) for L in LS}
    NS = 400
    sim = {L: [] for L in LS}
    for _ in range(NS):
        x = null_text(n, pdbl)
        for L in LS:
            sim[L].append(count(x, L, MINREP[L]))
    from fingerprint import prose_corpus
    eng = np.array(prose_corpus("runes", "train")[:n]); ctl = eng.copy()
    for a in range(0, n, 30):
        T = rng.permutation(N); ctl[a:a + 30] = T[eng[a:a + 30]]
    print(f"control text: doubles {float((ctl[1:] == ctl[:-1]).mean()):.4f} (English doubles kept)")
    print("window  min repeats   real pairs   null mean  null 95 %  null max   P(null >= real)   control (alphabet changes every 30 runes)")
    for L in LS:
        s = np.array(sim[L]); r = real[L][0]
        print(f"  {L:3d}      {MINREP[L]:2d}        {r:6d}      {s.mean():8.2f}   {np.percentile(s, 95):7.1f}   {s.max():6d}      {(s >= r).mean():.3f}            {count(ctl, L, MINREP[L])}")
    print("isomorphic window pairs of the real text, longest windows first:")
    shown = 0
    for L in reversed(LS):
        for a, b in real[L][1][:6]:
            print(f"   L {L}: positions {a} and {b} (distance {b - a}):  {' '.join(lp.LAT[x] for x in C[a:a + L])}   |   {' '.join(lp.LAT[x] for x in C[b:b + L])}")
            shown += 1
        if shown > 24:
            break
    print(f"[{time.time() - t0:.0f}s]")
