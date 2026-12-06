"""Passphrase-keyed key streams, large dictionary.
Passphrases: Emerson + Liber Primus vocabulary, LP sentences/lines/word pairs and
triples, numbers and primes, each in lower/UPPER/Capitalized form.
Constructions: digest chain, counter mode (suffix counter from 0 and from 1) with
md5/sha1/sha256/sha512, and RC4 keyed with the passphrase.
Byte mappings: byte % 29, rejection sampling (bytes < 232), base-29 digits of the digest.
Scored like prng_attack (first 60 runes of every unsolved section, both signs)."""
import sys, os, re, hashlib, time
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
from prng_attack import score_block, STARTS, K, N
from fingerprint import english_corpus

ENG = np.array(english_corpus(2000)[700:760])
ROOT = os.path.join(os.path.dirname(__file__), "..", "data")


def phrases(stage):
    out = []
    lp_txt = open(os.path.join(ROOT, "lp_translation.txt"), encoding="utf-8", errors="ignore").read()
    lp_words = re.findall(r"[A-Za-z']+", lp_txt)
    if stage == 1:
        raw = open(os.path.join(ROOT, "texts", "emerson_essays1.txt"), encoding="utf-8", errors="ignore").read()
        s, e = raw.find("*** START"), raw.find("*** END")
        out += sorted(set(w.lower() for w in re.findall(r"[A-Za-z]+", raw[s:e])))
        out += sorted(set(w.lower() for w in lp_words))
        for line in re.split(r"[\n.]", lp_txt):
            line = " ".join(re.findall(r"[A-Za-z']+", line)).lower()
            if line:
                out += [line, line.replace(" ", "")]
        low = [w.lower() for w in lp_words]
        for n in (2, 3, 4):
            for i in range(len(low) - n + 1):
                out += [" ".join(low[i:i + n]), "".join(low[i:i + n])]
        out += [str(i) for i in range(0, 20000)]
        out += ["cicada", "cicada3301", "cicada 3301", "3301", "1033", "liber primus", "liberprimus", "intus", "instar emergence",
                "circumference", "firfumferenfe", "diuinity", "divinity", "pilgrim", "self reliance", "emerson", "william blake",
                "the marriage of heaven and hell", "agrippa", "mabinogion", "gematria primus", "gematriaprimus", "runes", "futhorc",
                "the book of the law", "liber al vel legis", "do what thou wilt", "1231507051321", "845145127", "1595277641",
                "epiphany", "enlightenment", "priming", "a book of prime numbers", "onion", "tor", "outguess", "pgp", "7a35090f"]
    else:
        voc = sorted(set(w.lower() for w in lp_words))
        for a in voc:
            for b in voc:
                out += [a + b, a + " " + b]
    seen, res = set(), []
    for p in out:
        for v in (p, p.upper(), p.title()):
            if v not in seen:
                seen.add(v); res.append(v)
    return res


def map_bytes(buf, mapping):
    """buf: bytes of several digests -> list of key values."""
    if mapping == "mod":
        return [b % N for b in buf]
    if mapping == "rej":
        return [b % N for b in buf if b < 232]
    v, ds = int.from_bytes(buf, "big"), []
    while v:
        ds.append(v % N); v //= N
    return ds[::-1]


def hash_rows(plist, hname, mode):
    """Yield (name, row) for the three mappings."""
    need = 200  # bytes
    H = getattr(hashlib, hname)
    rows = {m: np.zeros((len(plist), K), dtype=np.int8) for m in ("mod", "rej", "b29")}
    ok = {m: np.ones(len(plist), dtype=bool) for m in rows}
    for i, p in enumerate(plist):
        seed = p.encode()
        buf = b""
        if mode == "iter":
            d = seed
            while len(buf) < need:
                d = H(d).digest(); buf += d
        else:
            j = 0 if mode == "ctr0" else 1
            while len(buf) < need:
                buf += H(seed + str(j).encode()).digest(); j += 1
        for m in rows:
            ks = map_bytes(buf, m)
            if len(ks) < K:
                ok[m][i] = False
            else:
                rows[m][i] = ks[:K]
    return rows, ok


def rc4_rows(plist, drop=0):
    """Vectorised RC4 for all passphrases of equal length."""
    W = K + 24
    rows = np.zeros((len(plist), W), dtype=np.int16)
    by_len = {}
    for i, p in enumerate(plist):
        by_len.setdefault(len(p.encode()), []).append(i)
    for ln, ids in by_len.items():
        if ln == 0 or ln > 256:
            continue
        keys = np.array([list(plist[i].encode()) for i in ids], dtype=np.int64)
        m = len(ids); ar = np.arange(m)
        Sbox = np.tile(np.arange(256, dtype=np.int64), (m, 1))
        j = np.zeros(m, dtype=np.int64)
        for i in range(256):
            j = (j + Sbox[:, i] + keys[:, i % ln]) & 255
            t = Sbox[ar, j].copy(); Sbox[ar, j] = Sbox[:, i]; Sbox[:, i] = t
        i = 0; j = np.zeros(m, dtype=np.int64)
        outb = np.zeros((m, W + drop), dtype=np.int64)
        for n in range(W + drop):
            i = (i + 1) & 255
            j = (j + Sbox[:, i]) & 255
            t = Sbox[ar, j].copy(); Sbox[ar, j] = Sbox[:, i]; Sbox[:, i] = t
            outb[:, n] = Sbox[ar, (Sbox[:, i] + Sbox[ar, j]) & 255]
        rows[ids] = outb[:, drop:]
    return rows


def selftest(row):
    saved = STARTS[0]
    STARTS[0] = (99, (ENG + row[:60]) % N)
    b, _ = score_block(row[None, :].astype(np.int64))
    STARTS[0] = saved
    return float(b[0])


def run(stage):
    plist = phrases(stage)
    print(f"stage {stage}: {len(plist)} passphrases"); sys.stdout.flush()
    overall = (-1e9, "")
    hashes = ("md5", "sha1", "sha256", "sha512") if stage == 1 else ("sha256", "sha512")
    modes = ("iter", "ctr0", "ctr1") if stage == 1 else ("iter",)
    for hname in hashes:
        for mode in modes:
            t = time.time(); best = (-1e9, ""); st = None; n = 0
            for a in range(0, len(plist), 100000):
                chunk = plist[a:a + 100000]
                rows, ok = hash_rows(chunk, hname, mode)
                for m, R in rows.items():
                    if st is None:
                        st = selftest(R[7])
                    b, info = score_block(R.astype(np.int64)); b[~ok[m]] = -1e9; n += int(ok[m].sum())
                    i = int(b.argmax())
                    if b[i] > best[0]:
                        best = (float(b[i]), f"{chunk[i]!r} map={m} section {STARTS[info[i] // 2][0]} sign {'+-'[info[i] % 2]}")
            print(f"{hname} {mode}: {n} streams, best {best[0]:.0f} at {best[1]}; self-test {st:.0f}  [{time.time()-t:.0f}s]"); sys.stdout.flush()
            overall = max(overall, best)
    for drop in ((0, 256, 768, 3072) if stage == 1 else (0,)):
        t = time.time(); best = (-1e9, ""); st = None; n = 0
        for a in range(0, len(plist), 50000):
            chunk = plist[a:a + 50000]
            R = rc4_rows(chunk, drop)
            for m in ("mod", "rej"):
                if m == "mod":
                    Km = (R[:, :K] % N)
                else:
                    Km = np.zeros((len(R), K), dtype=np.int16)
                    good = np.ones(len(R), dtype=bool)
                    for r in range(len(R)):
                        v = R[r][R[r] < 232]
                        if len(v) >= K:
                            Km[r] = v[:K] % N
                        else:
                            good[r] = False
                    Km = Km[good]; chunk_m = [c for c, g in zip(chunk, good) if g]
                names = chunk if m == "mod" else chunk_m
                if not len(Km):
                    continue
                if st is None:
                    st = selftest(Km[7])
                b, info = score_block(Km.astype(np.int64)); n += len(b)
                i = int(b.argmax())
                if b[i] > best[0]:
                    best = (float(b[i]), f"{names[i]!r} map={m} section {STARTS[info[i] // 2][0]} sign {'+-'[info[i] % 2]}")
        print(f"RC4 drop {drop}: {n} streams, best {best[0]:.0f} at {best[1]}; self-test {st:.0f}  [{time.time()-t:.0f}s]"); sys.stdout.flush()
        overall = max(overall, best)
    print(f"stage {stage} overall best {overall[0]:.0f}: {overall[1]}")


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
    print("English 60-rune text scores about -151 +- 12; anything above about -170 would be a hit.")
