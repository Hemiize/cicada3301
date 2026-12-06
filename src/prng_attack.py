"""PRNG key streams with guessable seeds, tested on the first 60 runes of every
unsolved section (two 30-rune halves, second half may slip 0-2 key positions).
Generators: Python MT (py2 and py3 mapping), NumPy RandomState, MSVC rand,
glibc rand, Java Random.nextInt. Seeds: 0..2^17, Cicada numbers, Unix seconds
2013-12-01 .. 2014-01-08."""
import sys, os, random, time
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
from deep_offset_sweep import LOGA, H, N

K = 2 * H + 4
SPECIAL = [3301, 1033, 33011033, 10333301, 3301 * 1033, 1231507051321, 7, 29, 109, 761, 509, 503, 2014, 2013, 2012,
           20140104, 20140105, 20140106, 1595277641, 845145127, 13, 17, 31, 3299, 3307, 1031, 1039, 10331, 33013301]
T0, T1 = 1385856000, 1389139200  # 2013-12-01 .. 2014-01-08 UTC
STARTS = []
for k in range(7, 16):
    c = lp.idx(S[k])
    if len(c) >= 60:
        STARTS.append((k, np.array(c[:60])))


def score_block(Kmat):
    """Kmat: (seeds, K) int array. Returns best score per seed over sections/signs, and argbest info."""
    best = np.full(Kmat.shape[0], -1e9); info = np.zeros(Kmat.shape[0], dtype=np.int64)
    for si, (k, c) in enumerate(STARTS):
        for sg, sign in enumerate((1, -1)):
            P1 = (c[None, :H] - sign * Kmat[:, :H]) % N
            s1 = LOGA[P1[:, :-1], P1[:, 1:]].sum(1)
            s2 = np.full(Kmat.shape[0], -1e9)
            for slip in (0, 1, 2):
                P2 = (c[None, H:] - sign * Kmat[:, H + slip:2 * H + slip]) % N
                s2 = np.maximum(s2, LOGA[P2[:, :-1], P2[:, 1:]].sum(1))
            tot = s1 + s2
            upd = tot > best
            best[upd] = tot[upd]; info[upd] = si * 2 + sg
    return best, info


def gen_py(seeds, style):
    out = np.empty((len(seeds), K), dtype=np.int64)
    R = random.Random()
    for i, s in enumerate(seeds):
        R.seed(int(s))
        if style == 3:
            out[i] = [R.randrange(29) for _ in range(K)]
        else:
            out[i] = [int(R.random() * 29) for _ in range(K)]
    return out


def gen_numpy(seeds):
    out = np.empty((len(seeds), K), dtype=np.int64)
    for i, s in enumerate(seeds):
        out[i] = np.random.RandomState(int(s) & 0xffffffff).randint(0, 29, K)
    return out


def gen_msvc(seeds):
    st = np.asarray(seeds, dtype=np.uint64) & np.uint64(0xffffffff)
    out = np.empty((len(st), K), dtype=np.int64)
    for j in range(K):
        st = (st * np.uint64(214013) + np.uint64(2531011)) & np.uint64(0xffffffff)
        out[:, j] = ((st >> np.uint64(16)) & np.uint64(0x7fff)).astype(np.int64) % 29
    return out


def gen_glibc(seeds):
    s = np.asarray(seeds, dtype=np.int64) & 0xffffffff
    s[s == 0] = 1
    n = len(s)
    r = np.zeros((344 + K + 34, n), dtype=np.int64)
    r[0] = s
    for i in range(1, 31):
        hi, lo = r[i - 1] // 127773, r[i - 1] % 127773
        w = 16807 * lo - 2836 * hi
        r[i] = np.where(w < 0, w + 2147483647, w)
    for i in range(31, 34):
        r[i] = r[i - 31]
    for i in range(34, 344 + K):
        r[i] = (r[i - 31] + r[i - 3]) & 0xffffffff
    return ((r[344:344 + K] >> 1) % 29).T.copy()


def gen_java(seeds):
    mask = np.uint64((1 << 48) - 1)
    st = (np.asarray(seeds, dtype=np.int64).astype(np.uint64) ^ np.uint64(0x5DEECE66D)) & mask
    out = np.empty((len(st), K), dtype=np.int64)
    for j in range(K):
        st = (st * np.uint64(0x5DEECE66D) + np.uint64(0xB)) & mask
        out[:, j] = (st >> np.uint64(17)).astype(np.int64) % 29
    return out


GENS = {"python MT randrange (py3)": lambda s: gen_py(s, 3), "python MT int(random()*29) (py2)": lambda s: gen_py(s, 2),
        "numpy RandomState.randint": gen_numpy, "MSVC rand()%29": gen_msvc, "glibc rand()%29": gen_glibc,
        "java Random.nextInt(29)": gen_java}

if __name__ == "__main__":
    # self-test: encrypt English with each generator at a known seed, expect detection
    from fingerprint import english_corpus
    eng = np.array(english_corpus(2000)[500:560])
    small = np.concatenate([np.arange(0, 1 << 17), np.array(SPECIAL)])
    tsec = np.arange(T0, T1)
    for gname, g in GENS.items():
        t = time.time()
        key = g(np.array([3301]))[0]
        saved = STARTS[0]
        STARTS[0] = (99, (eng + key[:60]) % N)
        b, _ = score_block(g(np.array([3300, 3301, 3302])))
        STARTS[0] = saved
        line = f"{gname}: self-test score at right seed {b[1]:.0f} (wrong seeds {b[0]:.0f}, {b[2]:.0f}); "
        best = (-1e9, None)
        sets = [("small+special", small)]
        if "python" not in gname and "numpy" not in gname:
            sets.append(("unix seconds Dec 2013-Jan 2014", tsec))
            sets.append(("0..2^24", np.arange(0, 1 << 24)))
        elif "py3" in gname or "py2" in gname:
            sets.append(("unix seconds 2014-01-01..01-08", np.arange(1388534400, T1)))
        tested = 0
        for sname, seeds in sets:
            for a in range(0, len(seeds), 200000):
                chunk = seeds[a:a + 200000]
                b, info = score_block(g(chunk)); tested += len(chunk)
                i = int(b.argmax())
                if b[i] > best[0]:
                    best = (float(b[i]), f"seed {int(chunk[i])} ({sname}) section {STARTS[info[i] // 2][0]} sign {'+-'[info[i] % 2]}")
        print(line + f"{tested} seeds, best real score {best[0]:.0f} at {best[1]}  [{time.time()-t:.0f}s]")
        sys.stdout.flush()
    print("English 60-rune text scores about -151 ± 12; anything above about -170 would be a hit.")
