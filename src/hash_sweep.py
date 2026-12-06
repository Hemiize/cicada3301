"""Hash-chain key streams (seeded with LP words, numbers and the 'An End' hash),
tested at the start of every unsolved section with the exact prefix search."""
import sys, os, hashlib
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import word_spans, S
from reject_attack import decode

LIMIT = 80
AN_END = bytes.fromhex(
    "36367763ab73783c7af284446c59466b4cd653239a311cb7116d4618dee09a84"
    "25893dc7500b464fdaf1672d7bef5e891c6e2274568926a49fb4f45132c2a8b4")
SEEDS = [AN_END, AN_END.hex().encode()] + [s.encode() for s in [
    "3301", "1033", "cicada", "cicada3301", "Cicada 3301", "liber primus", "LIBER PRIMUS", "liberprimus",
    "divinity", "DIVINITY", "circumference", "instar", "primality", "pilgrim", "an end", "AN END",
    "parable", "koan", "welcome", "the primes are sacred", "the totient function is sacred",
    "all things should be encrypted", "firfumferenfe", "self", "emerge", "wisdom"]]
HASHES = ["md5", "sha1", "sha256", "sha512", "sha3_512", "blake2b"]


def stream(seed, hname, mode, mapping, n=2 * LIMIT + 10):
    out, prev, i = [], seed, 0
    while len(out) < n:
        if mode == "iter":
            prev = hashlib.new(hname, prev).digest(); d = prev
        else:
            d = hashlib.new(hname, seed + str(i).encode()).digest(); i += 1
        if mapping == "byte%29":
            out += [b % 29 for b in d]
        else:
            v = int.from_bytes(d, "big"); ds = []
            while v:
                ds.append(v % 29); v //= 29
            out += ds[::-1]
    return out[:n]


STREAMS = {}
for s in SEEDS:
    for h in HASHES:
        for mode in ("iter", "ctr"):
            for mp in ("byte%29", "base29"):
                STREAMS[f"{h} {mode} {mp} seed={s[:12]!r}"] = stream(s, h, mode, mp)

if __name__ == "__main__":
    print(f"{len(STREAMS)} hash streams")
    for k in [x for x in range(7, 16) if x != 10 and (len(sys.argv) < 2 or x >= int(sys.argv[1]))]:
        pg = next(p for p in S[k].split("%") if len(lp.idx(p)) > 20)
        c = lp.idx(pg)[:LIMIT]
        spans = [(a, b) for a, b in word_spans(pg) if b <= len(c)]
        word_end = {b - 1: a for a, b in spans}
        tot = sum(b - a for a, b in spans)
        best = (0, "")
        for name, st in STREAMS.items():
            for off in range(0, 6):
                key = st[off:]
                for sign in (1, -1):
                    sc, pl = decode(c, word_end, key, sign)
                    if sc > best[0]:
                        best = (sc, f"{name} off={off} sign={sign:+d}: " + " ".join(lp.to_latin(pl[a:b]) for a, b in spans)[:90])
        print(f"sec {k:2d} first page: {best[0]:3d}/{tot} = {best[0]/max(1,tot):.0%}  {best[1]}")
        sys.stdout.flush()
