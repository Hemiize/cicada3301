"""Python random seeded with a passphrase string (what random.seed("phrase") does):
 py2: seed = hash(str) with the Python 2 string hash (64-bit and 32-bit builds)
 py3: seed version 2 (string + sha512), done by random.seed(str) itself
Key = randrange(29) in the Python 3 way (getrandbits rejection) and the Python 2 way
(int(random() * 29)). Passphrases as in hash_dict_attack (both stages)."""
import sys, os, random, time
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
from prng_attack import score_block, STARTS, K, N
from hash_dict_attack import phrases, selftest


def py2hash(s, bits):
    b = s.encode("latin-1", "ignore")
    if not b:
        return 0
    mask = (1 << bits) - 1
    x = (b[0] << 7) & mask
    for ch in b:
        x = ((1000003 * x) ^ ch) & mask
    x ^= len(b)
    x &= mask
    if x >= 1 << (bits - 1):
        x -= 1 << bits
    return -2 if x == -1 else x


def rows(plist, how, style):
    R = np.empty((len(plist), K), dtype=np.int64)
    rnd = random.Random()
    for i, p in enumerate(plist):
        if how == "py3 str":
            rnd.seed(p)
        else:
            rnd.seed(abs(py2hash(p, 64 if how == "py2 hash64" else 32)))
        if style == 3:
            R[i] = [rnd.randrange(29) for _ in range(K)]
        else:
            R[i] = [int(rnd.random() * 29) for _ in range(K)]
    return R


if __name__ == "__main__":
    assert py2hash("a", 64) == 12416037344 and py2hash("abc", 32) == -1600925533, (py2hash("a", 64), py2hash("abc", 32))
    for stage in (1, 2):
        plist = phrases(stage)
        print(f"stage {stage}: {len(plist)} passphrases"); sys.stdout.flush()
        for how in ("py2 hash64", "py2 hash32", "py3 str"):
            for style in (2, 3):
                t = time.time(); best = (-1e9, ""); st = None
                for a in range(0, len(plist), 100000):
                    chunk = plist[a:a + 100000]
                    R = rows(chunk, how, style)
                    if st is None:
                        st = selftest(R[7])
                    b, info = score_block(R)
                    i = int(b.argmax())
                    if b[i] > best[0]:
                        best = (float(b[i]), f"{chunk[i]!r} section {STARTS[info[i] // 2][0]} sign {'+-'[info[i] % 2]}")
                print(f"seed={how}, randrange style py{style}: best {best[0]:.0f} at {best[1]}; self-test {st:.0f}  [{time.time()-t:.0f}s]"); sys.stdout.flush()
    print("English 60-rune text scores about -151 +- 12; anything above about -170 would be a hit.")
