"""Word-indexed key, continued (uses the index laws of word_key_sweep.py):
 1. a key that repeats with period P in the word-indexed key position (P = 1..4000):
    runes with equal (index mod P) share an alphabet -> more equal runes inside a class.
 2. the book itself as key in word-indexed position: solved plaintext, solved ciphertext,
    the unsolved ciphertext (earlier parts as key for later ones), each forwards and
    backwards, every offset; tableau-free chi-square as in word_key_sweep.py.
Control for 1: English runes on the real word pattern, 10 % nulls, 29 random alphabets,
random key of period 733 under law A (per section)."""
import sys, os, time
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
import word_key_sweep as W
from fingerprint import prose_corpus
N = 29
t0 = time.time()
rng = np.random.default_rng(17)


def period_scan(c, n, pmax=4000):
    kappa = float((np.bincount(c, minlength=N) / len(c)) @ (np.bincount(c, minlength=N) / len(c)))
    out = np.empty(pmax + 1); out[0] = 0
    for P in range(1, pmax + 1):
        cls = n % P
        t = np.bincount(cls * N + c, minlength=P * N).reshape(P, N)
        sz = t.sum(1)
        coin = float((t * (t - 1)).sum()) / 2; pairs = float((sz * (sz - 1)).sum()) / 2
        out[P] = (coin - pairs * kappa) / np.sqrt(max(pairs * kappa * (1 - kappa), 1e-9))
    return out


eng = np.array(prose_corpus("runes", "train")[:W.NR]); nulls = rng.random(W.NR) < 0.10
TAB = np.array([rng.permutation(N) for _ in range(N)]); key = rng.integers(0, N, 733)
ctl = np.where(nulls, rng.integers(0, N, W.NR), TAB[key[W.LAWS["A sec"] % 733], eng])
z = period_scan(ctl, W.LAWS["A sec"], 1600)
print(f"control (period 733, law A sec): z = {z[733]:.1f} at 733, {z[1466]:.1f} at 1466; largest other {np.max(np.delete(z, [733, 1466])):.2f}")
for law, n in W.LAWS.items():
    z = period_scan(W.C, n)
    top = np.argsort(-z)[:6]
    print(f"      all periods: mean z {z[1:].mean():+.2f}, sd {z[1:].std():.2f}; periods above 2000: mean {z[2000:].mean():+.2f}")
    print(f"law {law}: periods 1-4000, largest z: " + ", ".join(f"{z[p]:.2f} (P = {p})" for p in top) + f"  [{time.time() - t0:.0f}s]")
    sys.stdout.flush()
# 2. the book as key
solved_plain = []
import solved as SV
for k, (name, fn) in SV.RECIPES.items():
    c = lp.idx(S[k]); spans = SV.word_spans(S[k])
    if fn is None:
        pl = SV.solve_section3(c, spans)[3]
    else:
        pl = fn(c, SV.find_skips(c, spans, SV.KEYFN[k]) if "unencrypted" in name else [])
    solved_plain += [int(x) for x in pl]
print(len(solved_plain), "runes of solved plaintext:", lp.to_latin(solved_plain[:60]))
sc = np.concatenate([np.array(lp.idx(S[k])) for k in range(len(S)) if k not in range(7, 16)])
streams = {"solved ciphertext": sc, "solved ciphertext reversed": sc[::-1], "whole book ciphertext": np.concatenate([np.array(lp.idx(S[k])) for k in range(len(S))]),
           "unsolved ciphertext": W.C.copy(), "unsolved ciphertext reversed": W.C[::-1].copy()}
if solved_plain:
    streams["solved plaintext"] = np.array(solved_plain); streams["solved plaintext reversed"] = np.array(solved_plain)[::-1]
for name, s in streams.items():
    L0 = len(s); s = np.tile(s, 2 + 15000 // L0 + 1)      # wrap around so that every offset is possible
    res = []
    for law, n in W.LAWS.items():
        m = min(L0, len(s) - int(n.max()) - 1)
        z = W.chi_offsets(s.astype(np.int64), n, m)
        if name.startswith("unsolved") or name.startswith("whole"):
            z[np.abs(z) > 60] = 0                      # the text as its own key at the identical place is trivial
        o = int(z.argmax()); res.append((float(z[o]), law, o, m))
    res.sort(reverse=True)
    print(f"{name} ({L0} runes) as word-indexed key: largest z {res[0][0]:.2f} (law {res[0][1]}, offset {res[0][2]}); other laws: " + ", ".join(f"{r[0]:.2f}" for r in res[1:]) + f"  [{time.time() - t0:.0f}s]")
    sys.stdout.flush()
