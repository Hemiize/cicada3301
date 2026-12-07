"""The 58,152-byte OutGuess extractions of the page images (random-looking, so far only tried as
an added key) as key material under the word-indexed laws, tableau-free (see word_key_sweep.py).
Reason to look again: five key values per word, four bytes each, need 4 * 5 * 2,896 = 57,920
bytes; the blobs have 58,152.
Key value = one byte, two bytes or four bytes (both byte orders) reduced mod 29, and the high
base-29 digit of a byte; laws A, B, C (word-indexed, five-cycle), R (one value per rune) and
one value per word; counted through the whole unread text or restarting in each section; every
byte offset that fits."""
import sys, os, glob, hashlib, time
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
import word_key_sweep as W
import word_key_sweep_d as D
N = 29
t0 = time.time()
laws = dict(W.LAWS); laws["R sec"] = np.concatenate([np.arange(len(lp.idx(S[k]))) for k in range(7, 16)]); laws["R all"] = np.arange(W.NR)
blobs = {}
for f in sorted(glob.glob(os.path.join(os.path.dirname(__file__), "..", "data", "outguess", "*.txt"))):
    raw = open(f, "rb").read()
    if len(raw) == 58152:
        blobs.setdefault(hashlib.sha1(raw).hexdigest(), (os.path.basename(f), raw))
print(len(blobs), "distinct blobs of 58,152 bytes:", ", ".join(n for n, _ in blobs.values()))


def streams(raw):
    b = np.frombuffer(raw, dtype=np.uint8).astype(np.int64)
    out = {("1 byte mod 29", 1): b % N, ("1 byte, high digit", 1): b // N}
    for k in (2, 4):
        be = np.zeros(len(b) - k + 1, dtype=np.int64); le = np.zeros(len(b) - k + 1, dtype=np.int64)
        for i in range(k):
            be = be * 256 + b[i:len(b) - k + 1 + i]; le = le + (b[i:len(b) - k + 1 + i] << (8 * i))
        out[(f"{k} bytes big-endian mod 29", k)] = be % N; out[(f"{k} bytes little-endian mod 29", k)] = le % N
    return out


def run(blobset, label):
    best = []
    for name, raw in blobset:
        for (sn, stride), s in streams(raw).items():
            for law, n in laws.items():
                m = min(len(s) - int(n.max()) * stride - 1, 30000)
                if m > 0:
                    z = W.chi_offsets(s, n * stride, m); o = int(z.argmax()); best.append((float(z[o]), name, sn, "law " + law, o, m))
            for unit in ("word sec", "word all"):
                n = D.UNITS[unit]; m = min(len(s) - int(n.max()) * stride - 1, 30000)
                if m > 0:
                    z = D.zlaw(s, n * stride, m); o = int(z.argmax()); best.append((float(z[o]), name, sn, "one value per " + unit, o, m))
        print(f"  {label} {name} done, largest z so far {max(best)[0]:.2f}  [{time.time() - t0:.0f}s]"); sys.stdout.flush()
    best.sort(reverse=True)
    return best


if __name__ == "__main__":
    # control: a blob used as pad for English text under law A all, four bytes big-endian, with a scrambled tableau
    from words2 import text_words, plain_spell
    rng = np.random.default_rng(8)
    name0, raw0 = next(iter(blobs.values()))
    s = streams(raw0)[("4 bytes big-endian mod 29", 4)]
    pt = np.array([x for w in text_words(os.path.join(os.path.dirname(__file__), "..", "data", "texts", "emerson_essays1.txt"))[5000:12000] for x in plain_spell(w)][:W.NR])
    tab = np.array([rng.permutation(N) for _ in range(N)])
    key = s[100 + laws["A all"] * 4]
    realC = W.C.copy(); W.C[:] = tab[key, pt]; col = W.COL.copy(); W.COL[:] = np.bincount(W.C, minlength=N)
    z = W.chi_offsets(s, laws["A all"] * 4, 232)
    print(f"control (English under a scrambled tableau, pad = blob {name0}, law A all, 4 bytes, offset 100): z = {z.max():.1f} at offset {int(z.argmax())}; other offsets at most {np.sort(z)[-2]:.1f}")
    W.C[:] = realC; W.COL[:] = col
    best = run(list(blobs.values()), "blob")
    print(f"{len(best)} combinations, {sum(b[5] for b in best)} offsets; largest z (a hit is far above 20):")
    for z, name, sn, law, o, m in best[:10]:
        print(f"   z = {z:5.2f}  {name}  {sn}  {law}  offset {o} of {m}")
    zs = np.array([b[0] for b in best]); print(f"   largest z per combination: mean {zs.mean():.2f}, sd {zs.std():.2f}")
    # null: random bytes of the same size
    nb = run([("random bytes", rng.integers(0, 256, 58152, dtype=np.uint8).tobytes())], "null")
    print(f"null (random bytes): largest z {nb[0][0]:.2f}; mean of the largest z per combination {np.mean([b[0] for b in nb]):.2f}")
