"""context_scan.py on the reversed text: key symbols taken from the ciphertext AFTER a rune
(following runes and words, sums of the next words, sums of everything that follows in the
word, clause or section).  A text that was enciphered from the end, or a word keyed by the word
after it, would show here and not in the forward scan.  The same 292 contexts and the same
shuffle statistics as context_scan.py; the control is the forward control run on reversed text."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import context_scan as CS
N = 29
rng = np.random.default_rng(5)


def rev(sec):
    c, spans, cst = sec; n = len(c)
    c2 = c[::-1].copy(); sp2 = [(n - b, n - a) for a, b in spans][::-1]
    # clause starts in the reversed text: a word is first of a clause if the original word after it started a clause, or it is the last word
    ce = np.zeros(len(spans), dtype=bool); ce[:-1] = cst[1:]; ce[-1] = True
    return c2, sp2, ce[::-1].copy()


if __name__ == "__main__":
    EW = [np.array(CS.rune_spell(w)) for w in CS.text_words(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "texts", "emerson_essays1.txt"))]
    EW = [w for w in EW if len(w)][10000:12900]
    TAB = np.array([rng.permutation(N) for _ in range(N)])
    # control: encipher from the end, key = sum of the FOLLOWING cipher word
    out = []; spans = []; prev = 0
    for w in EW[::-1]:
        w = w[::-1]; cw = np.where(rng.random(len(w)) < 0.10, rng.integers(0, N, len(w)), TAB[prev, w])
        spans.append((len(out), len(out) + len(cw))); out += cw.tolist(); prev = int(cw.sum()) % N
    cst = np.zeros(len(spans), dtype=bool); cst[::9] = True
    fwd = rev((np.array(out), spans, cst))          # the text as it would be printed
    CS.run([rev(fwd)], "control (English, 29 random alphabets, key = sum of the following cipher word, 10 % fillers)", nsh=10)
    CS.run([rev(s) for s in CS.load_real()], "real text reversed, sections 7-15")
