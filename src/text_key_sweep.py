"""A key TEXT consumed word by word (follows from the five-apart echo and "its words are the
map").  Key text: Emerson's Essays, First Series (the only Cicada-linked text on disk; it
contains Self-Reliance).  Tableau-free test as in word_key_sweep.py: runes whose key symbol
is equal share an alphabet.
 mode runes: the key text as a stream of runes (rune or letter spelling) under the index laws
             A, B, C (5 key runes per word ...) and R (one key rune per cipher rune), every offset.
 mode words: one key value per cipher word from the corresponding word of the key text
             (first rune, last rune, rune sum, prime sum, length; mod 29), every word offset.
Usage: text_key_sweep.py runes spelling law | words"""
import sys, os, time
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
from words2 import text_words, rune_spell, plain_spell
import word_key_sweep as W
N = 29
t0 = time.time()
TW = text_words(os.path.join(os.path.dirname(__file__), "..", "data", "texts", "emerson_essays1.txt"))
mode = sys.argv[1]
if mode == "runes":
    spelling, law = sys.argv[2], sys.argv[3] + " " + sys.argv[4]
    spell = rune_spell if spelling == "runes" else plain_spell
    s = np.array([x for w in TW for x in spell(w)], dtype=np.int64)
    laws = dict(W.LAWS); laws["R sec"] = np.concatenate([np.arange(len(lp.idx(S[k]))) for k in range(7, 16)]); laws["R all"] = np.arange(W.NR)
    n = laws[law]; m = len(s) - int(n.max()) - 1
    # control: plant at offset 12345 with 29 random alphabets and 10 % nulls
    rng = np.random.default_rng(3)
    from fingerprint import prose_corpus
    eng = np.array(prose_corpus("runes", "test")[:W.NR]); eng = np.resize(eng, W.NR); nulls = rng.random(W.NR) < 0.10
    TAB = np.array([rng.permutation(N) for _ in range(N)]); saved = W.C.copy()
    W.C[:] = np.where(nulls, rng.integers(0, N, W.NR), TAB[s[12345 + n], eng]); W.COL[:] = np.bincount(W.C, minlength=N)
    z = W.chi_offsets(s, n, 400) if False else None
    zc = np.concatenate([W.chi_offsets(s[12000:], n, 700)])
    print(f"control (key text at offset 12345, law {law}): z = {zc.max():.0f} at offset {12000 + int(zc.argmax())}; other offsets at most {np.sort(zc)[-2]:.1f}")
    W.C[:] = saved; W.COL[:] = np.bincount(W.C, minlength=N); sys.stdout.flush()
    z = W.chi_offsets(s, n, m)
    top = np.argsort(-z)[:6]
    print(f"Emerson ({spelling} spelling, {len(s)} runes), law {law}, {m} offsets: mean z {z.mean():+.2f}, sd {z.std():.2f}; largest " + ", ".join(f"{z[o]:.2f} (offset {o})" for o in top) + f"  [{time.time() - t0:.0f}s]")
else:
    import word_key_sweep_d as D
    PR = np.array(lp.PRIME)
    ws = [np.array(rune_spell(w)) for w in TW]; ws = [w for w in ws if len(w)]
    feats = {"first rune": [int(w[0]) for w in ws], "last rune": [int(w[-1]) for w in ws], "rune sum": [int(w.sum()) for w in ws],
             "prime sum": [int(PR[w].sum()) for w in ws], "length": [len(w) for w in ws], "second rune (or first)": [int(w[1]) if len(w) > 1 else int(w[0]) for w in ws]}
    rng = np.random.default_rng(3)
    for name, v in feats.items():
        s = (np.array(v) % N).astype(np.int64)
        for unit in ("word sec", "word all"):
            n = D.UNITS[unit]; m = len(s) - int(n.max()) - 1
            z = np.concatenate([D.zlaw(s[a:], n, min(4000, m - a)) for a in range(0, m, 4000)])
            top = np.argsort(-z)[:4]
            print(f"key word {name}, one per cipher {unit}: {m} word offsets, mean z {z.mean():+.2f}, sd {z.std():.2f}; largest " + ", ".join(f"{z[o]:.2f} (offset {o})" for o in top) + f"  [{time.time() - t0:.0f}s]")
            sys.stdout.flush()
