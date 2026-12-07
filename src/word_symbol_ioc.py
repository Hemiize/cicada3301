"""If the word lengths carry no word order, are the WORDS the symbols?  One number per cipher word
(sum of the Gematria primes, sum of the indices, product, alternating sum, first/last rune, length,
...) reduced mod m: does the stream of 2,896 symbols look like language (uneven counts, repeats)?
Printed: index of coincidence x m of the symbol stream and its z against the same words with the
runes shuffled inside the text (keeps word lengths), for m = 2..60; and the coincidence of
neighbouring symbols.  Control: an English text of 2,896 letters encoded as word sums mod 29."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from solved import S
from words2 import word_spans2
rng = np.random.default_rng(3)
PR = np.array(lp.PRIME)
runes = []; spans = []; pos = 0
for k in range(7, 16):
    c = lp.idx(S[k]); runes += c
    spans += [(pos + a, pos + b) for a, b in word_spans2(S[k])]; pos += len(c)
runes = np.array(runes)
FUN = {"sum of primes": lambda w: int(PR[w].sum()), "sum of indices": lambda w: int(w.sum()), "sum of (index + 1)": lambda w: int((w + 1).sum()),
       "alternating sum of indices": lambda w: int((w * (-1) ** np.arange(len(w))).sum()), "product of primes": lambda w: int(np.prod(PR[w].astype(object))),
       "first rune": lambda w: int(w[0]), "last rune": lambda w: int(w[-1]), "first + last": lambda w: int(w[0] + w[-1]), "last - first": lambda w: int(w[-1] - w[0]),
       "length": lambda w: len(w), "sum of primes + length": lambda w: int(PR[w].sum()) + len(w), "sum of squares of indices": lambda w: int((w * w).sum()),
       "weighted sum (place x index)": lambda w: int(((np.arange(len(w)) + 1) * w).sum()), "weighted sum (place x prime)": lambda w: int(((np.arange(len(w)) + 1) * PR[w]).sum())}


def ioc(v, m):
    h = np.bincount(np.asarray(v) % m, minlength=m).astype(float); n = h.sum()
    return (h * (h - 1)).sum() / (n * (n - 1)) * m


def stream(r, f):
    return [f(r[a:b]) for a, b in spans]


best = []
for name, f in FUN.items():
    if name == "length":
        continue
    real = stream(runes, f); sims = [stream(rng.permutation(runes), f) for _ in range(60)]
    for m in range(2, 61):
        x = ioc([v % m for v in real], m); s = np.array([ioc([v % m for v in sv], m) for sv in sims])
        z = (x - s.mean()) / (s.std() + 1e-12)
        rr = np.array(real) % m; adj = float((rr[1:] == rr[:-1]).mean()); sadj = np.array([(np.array(sv)[1:] % m == np.array(sv)[:-1] % m).mean() for sv in sims])
        best.append((z, name, m, x, s.mean(), (adj - sadj.mean()) / (sadj.std() + 1e-12)))
best.sort(reverse=True)
print(f"{len(best)} combinations (13 word functions x moduli 2-60); largest z of the unevenness against shuffled runes:")
for z, name, m, x, sm, za in best[:10]:
    print(f"  z {z:+.2f}  {name} mod {m}: IoC x m {x:.4f} (shuffled {sm:.4f}); neighbour repeats z {za:+.1f}")
zz = np.array([b[0] for b in best]); za = np.array([b[5] for b in best])
print(f"  all z: mean {zz.mean():+.2f}, sd {zz.std():.2f}, share above 3: {(zz > 3).mean():.3f}; neighbour-repeat z: largest {za.max():+.1f}, smallest {za.min():+.1f}")
# control: English letters carried by word sums mod 29 (random runes, last rune fixed to hit the sum)
from fingerprint import prose_corpus
eng = np.array(prose_corpus("runes", "train")[:len(spans)]); ctl = rng.integers(0, 29, len(runes))
for (a, b), p in zip(spans, eng):
    for t in range(29):
        ctl[b - 1] = t
        if int(ctl[a:b].sum()) % 29 == p:
            break
real = [int(ctl[a:b].sum()) for a, b in spans]
s = np.array([ioc([int(x[a:b].sum()) for a, b in spans], 29) for x in (rng.permutation(ctl) for _ in range(60))])
print(f"control (English runes carried by the index sum of each word mod 29): IoC x 29 {ioc(real, 29):.3f}, shuffled {s.mean():.3f} +- {s.std():.3f}, z {(ioc(real, 29) - s.mean()) / s.std():+.1f}")
