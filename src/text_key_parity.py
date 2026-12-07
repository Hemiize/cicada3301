"""Texts as key under the parity index laws of word_key_parity.py (and the laws A, B, C, R of
word_key_sweep.py for comparison), tableau-free.  Key elements: the runes of the text in rune
spelling, its letters (letter by letter), or one value per word (prime sum, index sum, length),
all mod 29; every offset that fits.  Usage: text_key_parity.py <text number 0..4>"""
import sys, os, re, html, time
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from solved import S
import word_key_sweep as W
import word_key_parity as P
from words2 import text_words, rune_spell, plain_spell
N = 29; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEXTS = [("Emerson, Essays", "data/texts/emerson_essays1.txt"), ("Mabinogion", "downloads/mabinogion/pg5160.txt"), ("Blake, Marriage", "downloads/blake_marriage/pg45315.txt"),
         ("Blake, Songs", "downloads/blake_songs/pg1934.txt"), ("Liber AL", "downloads/liber_al/engccxx.htm")]
laws = dict(P.PL); laws.update(W.laws()[1]); laws["R all"] = np.arange(W.NR)
PRm = np.array(lp.PRIME)


def streams(rel):
    tw = text_words(os.path.join(ROOT, rel)); out = {}
    R = []; Lt = []; wp = []; wsum = []; wl = []
    for x in tw:
        try: r = list(rune_spell(x)); l = list(plain_spell(x))
        except Exception: continue
        R += r; Lt += l; wp.append(int(PRm[r].sum())); wsum.append(int(sum(r))); wl.append(len(l))
    out["runes (rune spelling)"] = np.array(R); out["letters"] = np.array(Lt)
    out["word prime sums"] = np.array(wp) % N; out["word index sums"] = np.array(wsum) % N; out["word lengths (letters)"] = np.array(wl) % N
    return out


def run(name, st, t0):
    best = []
    for sn, s in st.items():
        s = s.astype(np.int64)
        for law, n in laws.items():
            m = len(s) - int(n.max()) - 1
            if m < 1: continue
            z = W.chi_offsets(s, n, m); o = int(z.argmax()); best.append((float(z[o]), sn, law, o, m))
        print(f"  {name}, {sn} ({len(s)} elements) done, largest z so far {max(best)[0]:.2f}  [{time.time() - t0:.0f}s]"); sys.stdout.flush()
    best.sort(reverse=True); return best


if __name__ == "__main__":
    t0 = time.time(); k = int(sys.argv[1]); name, rel = TEXTS[k]; rng = np.random.default_rng(11 + k)
    st = streams(rel)
    if k == 2:
        # control: English (another text) under law P2 all with this text's letters as key at offset 1234, scrambled tableau
        from fingerprint import prose_corpus
        eng = np.array(prose_corpus("runes", "train")[:W.NR]); TAB = np.array([rng.permutation(N) for _ in range(N)]); s = st["letters"].astype(np.int64)
        saved = W.C.copy(); W.C[:] = TAB[s[1234 + laws["P2 all"]], eng]; W.COL[:] = np.bincount(W.C, minlength=N)
        z = W.chi_offsets(s, laws["P2 all"], 3000); print(f"control (key = letters of {name} at offset 1234, law P2 all): z = {z.max():.1f} at {int(z.argmax())}; other offsets at most {np.sort(z)[-2]:.2f}")
        W.C[:] = saved; W.COL[:] = np.bincount(W.C, minlength=N)
    best = run(name, st, t0)
    print(f"{name}: {len(best)} combinations, {sum(b[4] for b in best)} offsets; largest z:")
    for z, sn, law, o, m in best[:8]: print(f"   z = {z:5.2f}  {sn}  law {law}  offset {o} of {m}")
    zs = np.array([b[0] for b in best]); print(f"   mean of the largest z per combination {zs.mean():.2f}")
