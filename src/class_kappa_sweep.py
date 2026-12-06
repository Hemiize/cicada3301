"""Alphabet-independent stream test.
If the cipher alphabet at position i is chosen by the value of a key stream s_(o+i) mod 29
(any polyalphabetic cipher: additive, subtractive, multiplicative, keyed/mixed alphabets,
Quagmire types ...), then all positions with the same key value share one simple
substitution, so equal cipher runes are more frequent among them (English kappa 1.7).
Statistic for offset o: number of pairs i < j < n with c_i = c_j and s_(o+i) = s_(o+j),
computed for all offsets at once with FFTs, as a z-score over the offsets.
Needs the key to stay aligned over the window (no skipped key elements)."""
import sys, os, time
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
import shift_sweep as ss
import shift_sweep3 as s3
from fingerprint import english_corpus

N = 29
n = 600           # runes per window
SIZE = 32768
rng = np.random.default_rng(11)


def stream_ffts(s):
    """rfft of E_d[t] = [s_t == s_(t+d)] for d = 1..n-1."""
    M = len(s)
    out = np.zeros((n - 1, SIZE // 2 + 1), dtype=np.complex64)
    for d in range(1, n):
        e = np.zeros(SIZE, dtype=np.float32)
        e[:M - d] = (s[:-d] == s[d:])
        out[d - 1] = np.fft.rfft(e)
    return out


def cipher_ffts(c):
    out = np.zeros((n - 1, SIZE // 2 + 1), dtype=np.complex64)
    for d in range(1, n):
        e = np.zeros(SIZE, dtype=np.float32)
        e[:n - d] = (c[:n - d] == c[d:n])
        out[d - 1] = np.conj(np.fft.rfft(e))
    return out


def scan(FE, FI, M):
    tot = np.fft.irfft((FE * FI).sum(axis=0), SIZE)[:M - n]
    z = (tot - tot.mean()) / tot.std()
    o = int(z.argmax())
    return float(z[o]), o


if __name__ == "__main__":
    funcs, _ = s3.build()
    streams = dict(ss.STREAMS); streams.update(funcs)
    streams = {k: np.asarray(v)[:20200] for k, v in streams.items() if len(v) >= 3000}
    print(len(streams), "streams,", n, "runes per window"); sys.stdout.flush()
    windows = []
    for k in (7, 8, 9, 11, 12, 13, 14, 15):
        c = np.array(lp.idx(S[k]))
        windows.append((f"sec {k} start", c[:n]))
        if len(c) >= 2 * n:
            windows.append((f"sec {k} runes {n}-{2 * n}", c[n:2 * n]))
    # control: English under a random mixed alphabet, multiplicative-additive mix chosen by the key value
    eng = np.array(english_corpus(3000)[500:500 + n])
    A = [rng.permutation(N) for _ in range(N)]         # an unrelated alphabet for every key value
    ks = streams["primes"][777:777 + n] if "primes" in streams else list(streams.values())[0][777:777 + n]
    ctrl = np.array([A[int(k)][int(p)] for p, k in zip(eng, ks)])
    windows.insert(0, ("control (29 unrelated alphabets, first stream at offset 777)", ctrl))
    FI = [(name, cipher_ffts(c)) for name, c in windows]
    best = {name: (-9, "") for name, _ in windows}
    t0 = time.time()
    for sname, s in streams.items():
        for direction in (1, -1):
            sv = s if direction == 1 else s[::-1]
            FE = stream_ffts(np.ascontiguousarray(sv))
            for name, fi in FI:
                z, o = scan(FE, fi, len(sv))
                if z > best[name][0]:
                    best[name] = (z, f"{sname} dir {direction:+d} offset {o}")
        print(f"  {sname} done [{time.time() - t0:.0f}s]"); sys.stdout.flush()
    print("\nbest z per window (noise maximum over all offsets and streams is about 5; an English hit about 10):")
    for name, _ in windows:
        print(f"  {name:62s} z = {best[name][0]:5.1f}  {best[name][1]}")
