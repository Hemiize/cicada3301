"""English reference numbers: letters d apart in continuous text (word breaks ignored) vs inside words;
IoC (x29) of letters by place from the word start / end (plain spelling), Emerson and Mabinogion."""
import sys, os; sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from words2 import text_words, plain_spell
for path in ("data/texts/emerson_essays1.txt", "downloads/mabinogion/pg5160.txt"):
    tw = [np.array(plain_spell(x)) for x in text_words(path)]; tw = [x for x in tw if len(x)]
    s = np.concatenate(tw)
    print(path)
    print("   continuous text, letters d apart: " + "  ".join(f"d{d}: {100*np.mean(s[d:]==s[:-d]):.2f}" for d in range(1, 9)))
    def ioc(v):
        h = np.bincount(v, minlength=29).astype(float); n = h.sum(); return 29 * (h * (h - 1)).sum() / (n * (n - 1))
    print("   IoC x29 all letters %.2f" % ioc(s))
    print("   IoC x29 by place from start: " + "  ".join(f"{j}: {ioc(np.array([x[j] for x in tw if len(x) > j])):.2f}" for j in range(6)))
    print("   IoC x29 by place from end:   " + "  ".join(f"{j}: {ioc(np.array([x[-1-j] for x in tw if len(x) > j])):.2f}" for j in range(6)))
    # IoC by place for words of length >= 2 only (the cipher sharing is between words of any length)
