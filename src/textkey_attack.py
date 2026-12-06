"""Running key = English text (+ optional math stream), all text offsets at once
(numpy), on every page prefix before the first ᚠ. Scored by an English bigram
model, top candidates re-scored by dictionary words."""
import sys, os, re
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as win
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import CANON, word_spans, S
from attacks import STREAMS as AST, solved_plain_runes
from fingerprint import english_corpus
from stream_sweep import STREAMS as SST

N = 29
corpus = english_corpus(60000)
A = np.full((N, N), 0.5)
for a, b in zip(corpus, corpus[1:]):
    A[a, b] += 1
LOGA = np.log(A / A.sum(1, keepdims=True))


def text_runes(path):
    raw = open(path, encoding="utf-8", errors="ignore").read()
    s, e = raw.find("*** START"), raw.find("*** END")
    raw = raw[s:e] if s >= 0 and e > s else raw
    raw = raw.upper().replace("V", "U").replace("K", "C").replace("Q", "CW").replace("Z", "S")
    out = []
    for w in re.findall(r"[A-Z]+", raw):
        try:
            out += lp.word_key(w)
        except ValueError:
            pass
    return np.array(out, dtype=np.int64)


TEXTS = {
    "emerson essays I": text_runes(os.path.join(os.path.dirname(__file__), "..", "data", "texts", "emerson_essays1.txt")),
    "LP solved plaintext": np.array(solved_plain_runes(), dtype=np.int64),
}
STREAMS = {"none": [0] * 200}
for k in ("primes", "primes-1 (totient)", "phi(n)", "n", "pi digits", "e digits"):
    STREAMS[k] = AST[k]
STREAMS["pi b29"] = SST["pi b29"]


def dict_hits(p, spans):
    h = 0
    for a, b in spans:
        w = lp.to_latin(list(p[a:b])).replace("ING", "NG")
        if b - a >= 2 and w in CANON:
            h += b - a
    return h


pages = [(k, j, pg) for k in [16] + list(range(7, 16)) for j, pg in enumerate(S[k].split("%")) if len(lp.idx(pg)) > 20]
print({k: len(v) for k, v in TEXTS.items()}, "runes of key text")
for k, jpg, pg in pages:
    c = np.array(lp.idx(pg))
    first_f = int(np.argmax(c == 0)) if (c == 0).any() else len(c)
    L = min(first_f, 40)
    spans = [(a, b) for a, b in word_spans(pg) if b <= L]
    tot = sum(b - a for a, b in spans)
    if tot < 8:
        continue
    best = (0, "")
    for tname, T in TEXTS.items():
        W = win(T, L)  # (offsets, L)
        for sname, st in STREAMS.items():
            s = np.array(st[:L], dtype=np.int64)
            for ts in (1, -1):
                for ss in ((1, -1) if sname != "none" else (1,)):
                    P = (c[:L][None, :] - ts * W - ss * s[None, :]) % N
                    sc = LOGA[P[:, :-1], P[:, 1:]].sum(1)
                    for off in np.argsort(sc)[-25:]:
                        h = dict_hits(P[off], spans)
                        if h > best[0]:
                            best = (h, f"{tname} off={off} text{ts:+d} {sname}{ss:+d}: " + " ".join(lp.to_latin(list(P[off][a:b])) for a, b in spans))
    print(f"sec {k:2d} page {jpg:2d}: {best[0]:2d}/{tot} = {best[0]/tot:.0%}  {best[1][:120]}")
    sys.stdout.flush()
