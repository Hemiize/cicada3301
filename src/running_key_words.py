"""Running key of unknown English text.  cipher = plain + key (or plain - key, key - plain), where the key
is some English text running under the plaintext (any book, unknown).  For a cipher word of 8+ runes every
dictionary word implies a key fragment; the right one reads as English.  Score every implied fragment with
a 4-gram model of English (rune spelling and letter spelling, no spaces) and keep the best per word.
Compare the best scores with those of shuffled cipher words.  Control: Emerson enciphered with the
Mabinogion as running key.   Output: running_key_words.txt"""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK
from lag_signature import build_dictionary, L, first, nw, c0, N, ROOT
from words2 import rune_spell, plain_spell, text_words


def stream(path, spell):
    out = []
    for wd in text_words(path):
        try:
            r = spell(wd)
        except Exception:
            continue
        out.extend(int(v) for v in r)
    return np.array(out, dtype=int)


def model(s):
    c4 = np.full((N,) * 4, 0.05); np.add.at(c4, (s[:-3], s[1:-2], s[2:-1], s[3:]), 1)
    c3 = c4.sum(3, keepdims=True); lp4 = np.log(c4 / c3) + np.log(N)          # log-likelihood ratio against uniform
    c2 = np.full((N, N), 0.5); np.add.at(c2, (s[:-1], s[1:]), 1); lp2 = np.log(c2 / c2.sum(1, keepdims=True)) + np.log(N)
    c1 = np.bincount(s, minlength=N) + 0.5; lp1 = np.log(c1 / c1.sum()) + np.log(N)
    c3b = np.full((N, N, N), 0.2); np.add.at(c3b, (s[:-2], s[1:-1], s[2:]), 1); lp3 = np.log(c3b / c3b.sum(2, keepdims=True)) + np.log(N)
    return lp1, lp2, lp3, lp4


def score(M, K):
    lp1, lp2, lp3, lp4 = M
    s = lp1[K[:, 0]] + lp2[K[:, 0], K[:, 1]] + lp3[K[:, 0], K[:, 1], K[:, 2]]
    for j in range(3, K.shape[1]):
        s = s + lp4[K[:, j - 3], K[:, j - 2], K[:, j - 1], K[:, j]]
    return s


def best_scores(c, D, M, lmin=8):
    out = {"c = p + k": [], "c = p - k": [], "c = k - p": []}; info = []
    for t in np.where(L >= lmin)[0]:
        l = int(L[t])
        if l not in D:
            continue
        X = c[first[t]:first[t] + l]; W = D[l]
        for name, K in (("c = p + k", (X - W) % N), ("c = p - k", (W - X) % N), ("c = k - p", (X + W) % N)):
            s = score(M, K); q = int(s.argmax()); out[name].append(float(s[q])); info.append((float(s[q]), name, int(t), q, l))
    return {k: np.array(v) for k, v in out.items()}, info


if __name__ == "__main__":
    out = open(os.path.join(ROOT, "running_key_words.txt"), "w", encoding="utf-8")

    def Pr(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); out.write(s + "\n"); out.flush()

    D, names = build_dictionary()
    em = os.path.join(ROOT, "data/texts/emerson_essays1.txt"); kj = os.path.join(ROOT, "downloads/kjv_bible/pg10.txt"); mb = os.path.join(ROOT, "downloads/mabinogion/pg5160.txt")
    rng = np.random.default_rng(9)
    for spell_name, spell in (("rune spelling", rune_spell), ("letter spelling", plain_spell)):
        s = np.concatenate([stream(em, spell), stream(kj, spell)]); M = model(s)
        # sanity: score of real English fragments (Mabinogion) and of random fragments
        mbs = stream(mb, spell); st = rng.integers(0, len(mbs) - 12, 3000)
        for l in (8, 10):
            e = score(M, np.stack([mbs[a:a + l] for a in st])); r = score(M, rng.integers(0, N, (3000, l)))
            Pr(f"[{spell_name}] fragments of {l} runes: English text mean {e.mean():+.1f} (10th percentile {np.percentile(e, 10):+.1f}); random runes mean {r.mean():+.1f}")
        real, info = best_scores(c0, D, M)
        nul = [best_scores(rng.permutation(c0), D, M)[0] for _ in range(2)]
        for k in real:
            nv = np.concatenate([x[k] for x in nul]); thr = np.percentile(nv, 99)
            Pr(f"[{spell_name}] {k}: {len(real[k])} words of 8+ runes; best key-fragment score per word: mean {real[k].mean():+.2f} (shuffled {nv.mean():+.2f} +- {nv.std() / np.sqrt(len(real[k])):.2f}); above the shuffled 99th percentile ({thr:+.1f}): {(real[k] > thr).sum()} (expected {0.01 * len(real[k]):.1f})")
        info.sort(key=lambda r: -r[0])
        for sc, name, t, q, l in info[:5]:
            X = c0[first[t]:first[t] + l]; W = D[l][q]; K = {"c = p + k": (X - W) % N, "c = p - k": (W - X) % N, "c = k - p": (X + W) % N}[name]
            Pr(f"      best: word {t} {name}: plain {names.get(tuple(int(v) for v in W), '?')}, key {'-'.join(lp.LAT[v] for v in K)}  score {sc:+.1f}")
        # control: Emerson words as plaintext (in the text's word lengths), key = Mabinogion running text
        toks = {}
        for wd in text_words(em):
            try:
                r = rune_spell(wd)
            except Exception:
                continue
            toks.setdefault(len(r), []).append(np.asarray(r, dtype=int))
        x = c0.copy(); kpos = 5000
        for t in range(nw):
            l = int(L[t])
            if l in toks:
                x[first[t]:first[t] + l] = (toks[l][rng.integers(len(toks[l]))] + mbs[kpos + first[t]:kpos + first[t] + l]) % N
        ctl, _ = best_scores(x, D, M)
        for k in ("c = p + k",):
            nv = np.concatenate([q[k] for q in nul]); thr = np.percentile(nv, 99)
            Pr(f"[{spell_name}] control (Emerson words + Mabinogion as running key in {spell_name}) {k}: mean {ctl[k].mean():+.2f}; above the shuffled 99th percentile: {(ctl[k] > thr).sum()} of {len(ctl[k])}")
