"""Gap 2.  D-J-U B-E-I stands at section 13 offset 28 and section 15 offset 3,310.  If it is the
same plaintext twice under an added key, the six key values are equal mod 29 in both places.
For each stream: (A) key restarted per section, skips s13, s15 = 0..999: stream windows at
28 + s13 and 3,310 + s15 must agree; (B) one stream running through the whole unread text
(distance 6,395), start 0..13,000.  Variants: no retry, or one skipped key element inside one of
the two windows.  Chance per pair about 29^-6 (28^-6 for streams without 0).  Control: the
count on the same stream with its values shuffled, and a planted case."""
import sys, os, io, contextlib
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
class _Q(io.StringIO):
    def reconfigure(self, **k): pass
_o = sys.stdout; sys.stdout = _Q()
import shift_sweep as SS
sys.stdout = _o
N = 29
rng = np.random.default_rng(3)
SHAPES = [list(range(6))] + [list(range(j)) + list(range(j + 1, 7)) for j in range(1, 6)]   # no skip, or one skipped element after j runes


def code(st, shape):
    m = len(st) - 7; v = np.zeros(m, np.int64)
    for q in shape: v = v * N + st[q:q + m]
    return v


def countA(st):
    hits = []
    if len(st) < 4320: return None
    for i1, s1 in enumerate(SHAPES):
        for i2, s2 in enumerate(SHAPES):
            if i1 and i2: continue
            a = code(st, s1)[28:1028]; b = code(st, s2)[3310:4310]
            com = np.intersect1d(a, b)
            for v in com:
                for x in np.flatnonzero(a == v):
                    for y in np.flatnonzero(b == v): hits.append((int(x), int(y), i1, i2))
    return hits


def countB(st):
    if len(st) < 13100: return None
    hits = []
    for i1, s1 in enumerate(SHAPES):
        for i2, s2 in enumerate(SHAPES):
            if i1 and i2: continue
            v1 = code(st, s1); v2 = code(st, s2); m = min(len(v1) - 12951, 13000)
            if m <= 0: continue
            for sk in range(0, 6):     # retries before the second window shift it by 0..5 further
                k = np.flatnonzero(v1[6555:6555 + m - sk] == v2[12950 + sk:12950 + sk + m - sk])
                hits += [(int(x), sk, i1, i2) for x in k]
    return hits


print("stream: (A) restart per section, 1,000 x 1,000 skips x 11 shapes: hits [shuffled stream] | (B) running stream, 13,000 starts x 11 shapes x 6 slips: hits [shuffled]")
tot = [0, 0, 0, 0]
for name, st in SS.STREAMS.items():
    st = np.asarray(st); sh = rng.permutation(st)
    A = countA(st); As = countA(sh); B = countB(st); Bs = countB(sh)
    per = "" if len(np.unique(st[:4000])) > 20 else "  (few values)"
    print(f"   {name:34s} A {('-' if A is None else len(A))!s:>4} [{('-' if As is None else len(As))!s:>3}]   B {('-' if B is None else len(B))!s:>4} [{('-' if Bs is None else len(Bs))!s:>3}]{per}" + ("   A hits (skip13, skip15, shapes): " + str(A[:6]) if A else "") + ("   B hits: " + str(B[:6]) if B else ""))
    for q, h in enumerate((A, As, B, Bs)): tot[q] += 0 if h is None else len(h)
print(f"all streams: A {tot[0]} [shuffled {tot[1]}], B {tot[2]} [shuffled {tot[3]}]; expected by chance per stream: A about {11e6 / 29 ** 6:.3f}, B about {11 * 6 * 13000 / 29 ** 6:.4f}")
# planted control: primes, section 13 skip 137, section 15 skip 842 would need equal windows; plant by copying
st = np.asarray(SS.STREAMS["primes"]).copy(); st[3310 + 842:3310 + 848] = st[28 + 137:28 + 143]
A = countA(st); print("control, primes with a planted equal window at skips (137, 842):", A)
