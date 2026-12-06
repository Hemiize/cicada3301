"""The OutGuess payloads of the Liber Primus page images (hex blocks inside signed messages)
as key material under the word-indexed laws, tableau-free (see word_key_sweep.py):
bytes mod 29, hex digits, and bytes read as base-29 digit pairs; laws A, B, C, R (stream per
rune) and D (one value per word); every offset."""
import sys, os, re, glob, hashlib, time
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
seen = {}
for f in sorted(glob.glob(os.path.join(os.path.dirname(__file__), "..", "data", "outguess", "*.txt"))):
    raw = open(f, encoding="utf-8", errors="ignore").read()
    body = raw.split("-----BEGIN PGP SIGNATURE-----")[0]
    hexs = "".join(re.findall(r"^[0-9a-fA-F]{8,}$", body, flags=re.M))
    if len(hexs) < 400:
        continue
    h = hashlib.sha1(hexs.encode()).hexdigest()
    seen.setdefault(h, (os.path.basename(f), hexs))
print(len(seen), "distinct hex payloads:", ", ".join(f"{n} ({len(x) // 2} bytes)" for n, x in seen.values()))
best = []
for name, hexs in seen.values():
    b = np.frombuffer(bytes.fromhex(hexs[:len(hexs) // 2 * 2]), dtype=np.uint8).astype(np.int64)
    streams = {"bytes mod 29": b % N, "hex digits": np.array([int(ch, 16) for ch in hexs], dtype=np.int64),
               "bytes, high digit base 29": (b // N) % N, "byte sums of 2 mod 29": (b[:-1] + b[1:]) % N, "bytes reversed mod 29": b[::-1] % N}
    for sn, s in streams.items():
        s = np.tile(s, 2 + 16000 // len(s))                    # wrap so that short payloads still cover the text
        L0 = len(s) // (2 + 16000 // (len(s) // (2 + 16000 // len(s)))) if False else None
        for law, n in laws.items():
            m = min(len(s) - int(n.max()) - 1, 30000)
            if m > 0:
                z = W.chi_offsets(s, n, m); o = int(z.argmax()); best.append((float(z[o]), name, sn, "law " + law, o))
        for unit in ("word sec", "word all"):
            n = D.UNITS[unit]; m = min(len(s) - int(n.max()) - 1, 30000)
            if m > 0:
                z = D.zlaw(s, n, m); o = int(z.argmax()); best.append((float(z[o]), name, sn, "one value per " + unit, o))
    print(f"  {name} done, largest z so far {max(best)[0]:.2f}  [{time.time() - t0:.0f}s]"); sys.stdout.flush()
best.sort(reverse=True)
print(f"{len(best)} combinations; largest z (a hit is far above 20):")
for z, name, sn, law, o in best[:8]:
    print(f"   z = {z:5.2f}  {name}  {sn}  {law}  offset {o}")
