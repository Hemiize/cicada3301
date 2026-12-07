"""What would the lag-6 law mean?  If the alphabets at places j and j+6 of a word were tied by
the map g(x) = 24 - 2x, the law would hold exactly where the plaintext has the same rune six
places apart.  Rate of equal runes d places apart inside words, English in rune spelling
(the tokens the mechanism subagent used) and the read pages, d = 1..8, against the cipher rates
of the best law at each distance.  Also the law by word-sum parity for every distance."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK, agx_lib
toks = agx_lib.english_tokens()
print(f"English tokens: {len(toks)}; example {[''.join(lp.LAT[x] for x in t) for t in toks[:8]]}")
for d in range(1, 9):
    eq = tot = 0
    for t in toks:
        t = np.asarray(t)
        if len(t) > d: eq += int((t[d:] == t[:-d]).sum()); tot += len(t) - d
    print(f"   English, same rune {d} apart inside a word: {eq} of {tot} = {100 * eq / tot:.2f} %")
