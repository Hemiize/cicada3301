"""Key texts under the laws of even_law_sweep.py (blocks of five key runes for even-sum words, any tableau).
Key = the runes of a text in order: the whole book as printed, the read pages' plaintext, Emerson's essays,
the Mabinogion, Blake (Marriage of Heaven and Hell, Songs), Liber AL; rune spelling and letter spelling.
Every starting point of the key in the text.  Statistic: chi-square z of the table 'key rune x cipher rune'.
Control: Emerson enciphered with the Mabinogion as key under law B2 at a random start.
Output: even_law_texts.txt"""
import sys, os, time, glob, re
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_argv = sys.argv; sys.argv = ["x"]
import even_law_sweep as E
sys.argv = _argv
import lp
from solved import S
from words2 import text_words, plain_spell, rune_spell
X = E.X; N = 29
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
MAXI = {k: int(v.max()) for k, v in E.LAWS.items()}


def spell_all(path, sp):
    out = []
    for w in text_words(path):
        try:
            out += list(sp(w))
        except Exception:
            pass
    return np.array(out, dtype=np.int64)


def run_text(s, c=None, B=3000):
    """largest z per law over every key start; returns {law: (z, start)} and all maxima"""
    c = E.C if c is None else c
    res = {}
    for nm, idx in E.LAWS.items():
        noff = len(s) - MAXI[nm] - 1
        if noff < 1:
            continue
        cc, ii = (c[E.EVEN], idx[E.EVEN]) if nm in E.EVONLY else (c, idx)
        best = (-9.0, -1); zs = []
        for a in range(0, noff, B):
            z = X.tab(s[a:], cc, ii, min(B, noff - a))
            zs.append(z)
            i = int(z.argmax())
            if z[i] > best[0]:
                best = (float(z[i]), a + i)
        zs = np.concatenate(zs)
        res[nm] = (best[0], best[1], noff, float(zs.mean()), float(zs.std()))
    return res


if __name__ == "__main__":
    t0 = time.time(); rng = np.random.default_rng(43)
    EXTRA = os.environ.get("EXTRA", "")            # "label=path;label=path": only these texts, own output file
    out = open(os.path.join(ROOT, "even_law_texts_extra.txt" if EXTRA else "even_law_texts.txt"), "a" if EXTRA else "w", encoding="utf-8")

    def P(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); out.write(s + "\n"); out.flush()

    texts = {}
    texts["the book as printed (all runes)"] = np.array([x for k in range(len(S)) for x in lp.idx(S[k])], dtype=np.int64)
    files = {"Emerson, Essays I": os.path.join(ROOT, "data", "texts", "emerson_essays1.txt")}
    for lab, pat in (("Mabinogion", "downloads/mabinogion/*.txt"), ("Blake, Marriage", "downloads/blake_marriage/*.txt"),
                     ("Blake, Songs", "downloads/blake_songs/*.txt"), ("Liber AL", "downloads/liber_al/*.txt")):
        g = sorted(glob.glob(os.path.join(ROOT, pat)))
        if g:
            files[lab] = g[0]
    pt = os.path.join(ROOT, "data", "lp_translation.txt")
    if os.path.exists(pt):
        files["read pages, plaintext"] = pt
    keep = {"Emerson, Essays I": files["Emerson, Essays I"], "Mabinogion": files.get("Mabinogion")}
    if EXTRA:
        files = dict(keep); texts = {}
        for item in EXTRA.split(";"):
            lab, pth = item.split("=", 1); files[lab] = pth
    for lab, pth in files.items():
        for sn, sp in (("rune spelling", rune_spell), ("letter spelling", plain_spell)):
            v = spell_all(pth, sp)
            if len(v) > 20000 or lab.startswith("read pages") or lab.startswith("Liber") or EXTRA:
                texts[f"{lab}, {sn}"] = v
    # control
    mab = [v for k, v in texts.items() if k.startswith("Mabinogion, rune")][0]
    em = [v for k, v in texts.items() if k.startswith("Emerson") and "rune" in k][0]
    st = int(rng.integers(0, len(mab) - 20000)); T = np.array([rng.permutation(N) for _ in range(N)])
    ctl = T[mab[st + E.LAWS["B2"]], em[5000:5000 + len(E.C)]]; ctl[~E.EVEN] = rng.integers(0, N, int((~E.EVEN).sum()))
    r = run_text(mab[max(0, st - 3000):st + 30000], ctl)
    P(f"control (Emerson under the Mabinogion from rune {st}, law B2, odd-sum words noise): " + "; ".join(f"{k} {v[0]:.0f}@{v[1] + max(0, st - 3000)}" for k, v in r.items()))
    for lab, v in texts.items():
        if EXTRA and (lab.startswith("Emerson") or lab.startswith("Mabinogion")):
            continue
        if len(v) < max(MAXI.values()) + 10:
            P(f"{lab}: {len(v)} runes, too short for the laws over the whole text; section laws only")
        r = run_text(v)
        top = max(r.items(), key=lambda kv: kv[1][0]) if r else None
        P(f"{lab} ({len(v)} runes): " + "; ".join(f"{k} {x[0]:.1f}@{x[1]} of {x[2]}" for k, x in r.items()) + f"  [{time.time() - t0:.0f}s]")
